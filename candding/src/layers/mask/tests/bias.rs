//! `AttentionMask::padding_with_bias`, the one constructor whose term is not a mask: it carries a learned
//! per-head, per-query-row value on every real key and removes none of them.

use super::*;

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
