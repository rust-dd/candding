use candle_core::Device;
use candle_core::Tensor;

use super::*;

#[test]
fn padding_mask_zeroes_real_tokens_and_floors_padding() {
  let attention_mask = Tensor::new(&[[1u32, 1, 0], [1, 1, 1]], &Device::Cpu).unwrap();
  let mask = AttentionMask::padding(&attention_mask, &[2, 3], 4, 64, DType::F16).unwrap();
  let additive = mask.additive().expect("padded rows produce a mask");
  assert_eq!(additive.dims(), &[2, 1, 1, 3]);
  assert_eq!(additive.dtype(), DType::F16);
  let values = additive
    .to_dtype(DType::F32)
    .unwrap()
    .flatten_all()
    .unwrap()
    .to_vec1::<f32>()
    .unwrap();
  assert_eq!(values, vec![0.0, 0.0, -65504.0, 0.0, 0.0, 0.0]);
  assert!(!mask.is_causal());
}

#[test]
fn padding_mask_is_none_without_padding() {
  let attention_mask = Tensor::new(&[[1u32, 1], [1, 1]], &Device::Cpu).unwrap();
  let mask = AttentionMask::padding(&attention_mask, &[2, 2], 2, 64, DType::F32).unwrap();
  assert!(mask.additive().is_none() && !mask.is_causal());
}

#[test]
fn causal_mask_is_upper_triangular_on_cpu() {
  let mask = AttentionMask::causal(3, 128, DType::F32, &Device::Cpu).unwrap();
  let values = mask
    .additive()
    .unwrap()
    .squeeze(0)
    .unwrap()
    .squeeze(0)
    .unwrap()
    .to_vec2::<f32>()
    .unwrap();
  let floor = f32::MIN;
  assert_eq!(
    values,
    vec![
      vec![0.0, floor, floor],
      vec![0.0, 0.0, floor],
      vec![0.0, 0.0, 0.0]
    ]
  );
  assert!(
    !mask.is_causal(),
    "the flag is only raised for the Metal kernel"
  );
}

#[test]
fn causal_mask_materializes_for_a_head_size_the_kernel_rejects() {
  let mask = AttentionMask::causal(3, 40, DType::F32, &Device::Cpu).unwrap();
  assert!(mask.additive().is_some());
}

/// Window 3 over six positions: row 0 has no padding, row 1 has two padded keys. A cell is visible when the
/// window covers it and the key is real, or when it is a position's own key.
#[test]
fn sliding_mask_combines_the_window_with_padding() {
  let attention_mask =
    Tensor::new(&[[1u32, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0]], &Device::Cpu).unwrap();
  let mask = AttentionMask::sliding(&attention_mask, &[6, 4], 3, 2, 64, DType::F32).unwrap();
  let additive = mask
    .additive()
    .expect("a window narrower than the sequence produces a mask");
  assert_eq!(additive.dims(), &[2, 1, 6, 6]);
  let rows = additive.squeeze(1).unwrap().to_vec3::<f32>().unwrap();
  let floor = f32::MIN;
  let (row0, row1) = (&rows[0], &rows[1]);
  for (i, (cols0, cols1)) in row0.iter().zip(row1.iter()).enumerate() {
    for (j, (&value0, &value1)) in cols0.iter().zip(cols1.iter()).enumerate() {
      let in_window = i.abs_diff(j) < 3;
      assert_eq!(value0 == 0.0, in_window, "row 0 ({i}, {j})");
      let visible1 = (in_window && j < 4) || i == j;
      assert_eq!(value1 == 0.0, visible1, "row 1 ({i}, {j})");
      if !visible1 {
        assert_eq!(value1, floor);
      }
    }
  }
  assert!(!mask.is_causal());
}

#[test]
fn sliding_mask_is_none_when_the_window_covers_everything() {
  let attention_mask = Tensor::new(&[[1u32, 1, 1]], &Device::Cpu).unwrap();
  let mask = AttentionMask::sliding(&attention_mask, &[3], 3, 1, 64, DType::F32).unwrap();
  assert!(mask.additive().is_none());
  let padded = Tensor::new(&[[1u32, 1, 0]], &Device::Cpu).unwrap();
  let mask = AttentionMask::sliding(&padded, &[2], 3, 1, 64, DType::F16).unwrap();
  let additive = mask.additive().expect("padding still needs a mask");
  assert_eq!(additive.dtype(), DType::F16);
  let rows = additive
    .to_dtype(DType::F32)
    .unwrap()
    .squeeze(1)
    .unwrap()
    .to_vec3::<f32>()
    .unwrap();
  assert_eq!(rows[0][0][2], -65504.0);
  assert_eq!(rows[0][0][1], 0.0);
}

/// A padding position further than the window from every real token: without its own key the row would be
/// entirely floored, and candle's Metal kernel divides by a zero softmax sum there.
#[test]
fn sliding_mask_leaves_no_row_entirely_floored() {
  let attention_mask = Tensor::new(&[[1u32, 1, 0, 0, 0, 0, 0, 0]], &Device::Cpu).unwrap();
  let mask = AttentionMask::sliding(&attention_mask, &[2], 2, 1, 64, DType::F32).unwrap();
  let rows = mask
    .additive()
    .expect("a padded row produces a mask")
    .squeeze(1)
    .unwrap()
    .to_vec3::<f32>()
    .unwrap();
  for (i, row) in rows[0].iter().enumerate() {
    let open: Vec<usize> = row
      .iter()
      .enumerate()
      .filter(|(_, value)| **value == 0.0)
      .map(|(j, _)| j)
      .collect();
    assert!(!open.is_empty(), "row {i} has no visible key");
    assert!(
      open.contains(&i),
      "row {i} cannot see its own key: {open:?}"
    );
  }
  assert_eq!(
    rows[0][7],
    vec![
      f32::MIN,
      f32::MIN,
      f32::MIN,
      f32::MIN,
      f32::MIN,
      f32::MIN,
      f32::MIN,
      0.0
    ]
  );
}

#[test]
fn mask_floor_per_dtype() {
  assert_eq!(mask_min(DType::F16), -65504.0);
  assert_eq!(mask_min(DType::F32), f32::MIN as f64);
  assert!(mask_min(DType::BF16) < -3.0e38);
}

/// A `(1, heads, seq, seq)` bias whose value at `(head, i, j)` is `head * 100 + i * 10 + j`, so a transposition of
/// the last two axes, a head-order mistake or a shape that only happens to broadcast is visible in the numbers
/// rather than only in the shape.
fn ramp_bias(heads: usize, seq: usize) -> Tensor {
  let mut values = Vec::with_capacity(heads * seq * seq);
  for h in 0..heads {
    for i in 0..seq {
      for j in 0..seq {
        values.push((h * 100 + i * 10 + j) as f32);
      }
    }
  }
  Tensor::from_vec(values, (1, heads, seq, seq), &Device::Cpu).unwrap()
}

/// The value a dtype's floor takes after the single cast at the end of the constructor.
fn floor_in(dtype: DType) -> f32 {
  Tensor::new(&[mask_min(dtype) as f32], &Device::Cpu)
    .unwrap()
    .to_dtype(dtype)
    .unwrap()
    .to_dtype(DType::F32)
    .unwrap()
    .to_vec1::<f32>()
    .unwrap()[0]
}

/// Row 0 has one padded key, row 1 has none. Every real key carries the bias for its own head, query row and key
/// column; every padded key carries exactly the dtype floor, whatever the bias said there.
#[test]
fn padding_with_bias_keeps_the_bias_and_floors_the_padded_keys() {
  let attention_mask = Tensor::new(&[[1u32, 1, 0], [1, 1, 1]], &Device::Cpu).unwrap();
  let bias = ramp_bias(2, 3);
  let mask =
    AttentionMask::padding_with_bias(&attention_mask, &[2, 3], &bias, 2, 64, DType::F32).unwrap();
  let additive = mask
    .additive()
    .expect("padding_with_bias never returns none()");
  assert_eq!(additive.dims(), &[2, 2, 3, 3]);
  assert!(!mask.is_causal());
  let values = additive.flatten_all().unwrap().to_vec1::<f32>().unwrap();
  let at = |b: usize, h: usize, i: usize, j: usize| values[((b * 2 + h) * 3 + i) * 3 + j];
  let floor = floor_in(DType::F32);
  for h in 0..2 {
    for i in 0..3 {
      for j in 0..3 {
        let expected = (h * 100 + i * 10 + j) as f32;
        assert_eq!(at(1, h, i, j), expected, "row 1 ({h}, {i}, {j})");
        let expected0 = if j == 2 { floor } else { expected };
        assert_eq!(at(0, h, i, j), expected0, "row 0 ({h}, {i}, {j})");
      }
    }
  }
}

/// With nothing padded the constructor keeps the bias's own leading dimension of 1 on the matmul path rather than
/// materializing `batch` identical copies; `single_matches_batch` and the length-sorted batching produce unpadded
/// chunks often enough for the three lines to pay for themselves.
#[test]
fn padding_with_bias_keeps_one_row_when_nothing_is_padded() {
  let attention_mask = Tensor::new(&[[1u32, 1], [1, 1]], &Device::Cpu).unwrap();
  let bias = ramp_bias(3, 2);
  let mask =
    AttentionMask::padding_with_bias(&attention_mask, &[2, 2], &bias, 3, 64, DType::F32).unwrap();
  let additive = mask
    .additive()
    .expect("padding_with_bias never returns none()");
  assert_eq!(additive.dims(), &[1, 3, 2, 2]);
  assert_eq!(
    additive.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
    bias.flatten_all().unwrap().to_vec1::<f32>().unwrap()
  );
  assert!(!mask.is_causal());
}

/// The mask must carry the query's dtype: candle bails with `Mask type {mask_type:?} must match q type {itype:?}`
/// and the matmul path's `broadcast_add` would be a dtype error otherwise. The bias arrives in F32, the composition
/// happens in F32, and there is one cast at the end.
#[test]
fn padding_with_bias_casts_once_at_the_end_in_every_dtype() {
  let attention_mask = Tensor::new(&[[1u32, 0]], &Device::Cpu).unwrap();
  let bias = ramp_bias(1, 2);
  for dtype in [DType::F32, DType::F16, DType::BF16] {
    let mask =
      AttentionMask::padding_with_bias(&attention_mask, &[1], &bias, 1, 64, dtype).unwrap();
    let additive = mask
      .additive()
      .expect("padding_with_bias never returns none()");
    assert_eq!(additive.dtype(), dtype, "{dtype:?}");
    let values = additive
      .to_dtype(DType::F32)
      .unwrap()
      .flatten_all()
      .unwrap()
      .to_vec1::<f32>()
      .unwrap();
    assert_eq!(values[0], 0.0, "{dtype:?} real key, bias 0");
    assert_eq!(values[1], floor_in(dtype), "{dtype:?} padded key");
    assert_eq!(values[2], 10.0, "{dtype:?} real key, bias 10");
    assert_eq!(values[3], floor_in(dtype), "{dtype:?} padded key");
  }
}

/// `mask_min(F16)` is -65504.0, the largest finite half, so addition and selection agree for a bias of
/// `all-mpnet-base-v2`'s own magnitude, -11.2694: the sum rounds back to the floor. They part company past about
/// sixteen, which is the magnitude this test uses, so deleting the selection and adding instead turns the padded
/// key into -inf here and a fully padded row into NaN after the softmax.
#[test]
fn a_large_negative_bias_never_pushes_a_padded_key_past_the_floor() {
  let attention_mask = Tensor::new(&[[1u32, 0]], &Device::Cpu).unwrap();
  let bias = Tensor::from_vec(
    vec![-24.0f32, -24.0, -24.0, -24.0],
    (1, 1, 2, 2),
    &Device::Cpu,
  )
  .unwrap();
  for dtype in [DType::F16, DType::BF16] {
    let mask =
      AttentionMask::padding_with_bias(&attention_mask, &[1], &bias, 1, 64, dtype).unwrap();
    let values = mask
      .additive()
      .unwrap()
      .to_dtype(DType::F32)
      .unwrap()
      .flatten_all()
      .unwrap()
      .to_vec1::<f32>()
      .unwrap();
    assert!(
      values.iter().all(|v| v.is_finite()),
      "{dtype:?}: {values:?}"
    );
    assert_eq!(values[1], floor_in(dtype), "{dtype:?} padded key");
    assert!(
      (values[0] + 24.0).abs() < 0.2,
      "{dtype:?} real key kept the bias: {}",
      values[0]
    );
  }
}
