//! Masked scaled dot-product attention shared by every family.

use candle_core::DType;
use candle_core::Result;
use candle_core::Tensor;
use candle_nn::ops::softmax_last_dim;

/// Head sizes candle's Metal kernel accepts. candle also lists 512, but rejects it for F32 full attention (the tile exceeds Metal's 32 KB threadgroup memory), so candding leaves 512 out and uses the matmul path there.
const SDPA_HEAD_DIMS: &[usize] = &[32, 64, 72, 80, 96, 128, 256];

/// Most negative finite value for a dtype; `-inf` would turn fully masked rows into NaN.
pub fn mask_min(dtype: DType) -> f64 {
  match dtype {
    DType::F16 => -65504.0,
    DType::BF16 => -3.3895e38,
    _ => f32::MIN as f64,
  }
}

/// `(batch, seq)` mask with 1 for real tokens to an additive mask, `None` when no row is padded.
/// Shape is `(batch, 1, 1, seq)`, except on Metal where it is pre-broadcast and made contiguous
/// to `(batch, num_heads, seq, seq)` for candle's SDPA kernel.
pub fn additive_mask(
  attention_mask: &Tensor,
  lengths: &[usize],
  num_heads: usize,
  dtype: DType,
) -> Result<Option<Tensor>> {
  let (batch, seq) = attention_mask.dims2()?;
  if lengths.iter().all(|&len| len == seq) {
    return Ok(None);
  }
  let inverted = attention_mask.to_dtype(DType::F32)?.affine(-1.0, 1.0)?;
  let mask = inverted
    .affine(mask_min(dtype), 0.0)?
    .to_dtype(dtype)?
    .reshape((batch, 1, 1, seq))?;
  if attention_mask.device().is_metal() {
    return Ok(Some(
      mask
        .broadcast_as((batch, num_heads, seq, seq))?
        .contiguous()?,
    ));
  }
  Ok(Some(mask))
}

/// Attention over `(batch, heads, seq, head_dim)` tensors; the mask is added after scaling.
pub fn scaled_dot_product(
  q: &Tensor,
  k: &Tensor,
  v: &Tensor,
  mask: Option<&Tensor>,
  scale: f64,
) -> Result<Tensor> {
  let head_dim = q.dim(3)?;
  if q.device().is_metal() && SDPA_HEAD_DIMS.contains(&head_dim) {
    return metal_sdpa(q, k, v, mask, scale);
  }
  let scores = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * scale)?;
  let scores = match mask {
    Some(mask) => scores.broadcast_add(mask)?,
    None => scores,
  };
  softmax_last_dim(&scores)?.matmul(&v.contiguous()?)
}

/// candle's Metal kernel needs a contiguous `(batch, heads, seq, kv_seq)` mask in the query dtype.
fn metal_sdpa(
  q: &Tensor,
  k: &Tensor,
  v: &Tensor,
  mask: Option<&Tensor>,
  scale: f64,
) -> Result<Tensor> {
  candle_nn::ops::sdpa(
    &q.contiguous()?,
    &k.contiguous()?,
    &v.contiguous()?,
    mask,
    false,
    scale as f32,
    1.0,
  )
}

#[cfg(test)]
mod tests {
  use candle_core::Device;

  use super::*;

  fn t(data: &[f32], shape: (usize, usize, usize, usize)) -> Tensor {
    Tensor::from_slice(data, shape, &Device::Cpu).unwrap()
  }

  #[test]
  fn additive_mask_zeroes_real_tokens_and_floors_padding() {
    let mask = Tensor::new(&[[1u32, 1, 0]], &Device::Cpu).unwrap();
    let additive = additive_mask(&mask, &[2], 4, DType::F32).unwrap().unwrap();
    assert_eq!(additive.dims(), &[1, 1, 1, 3]);
    let values = additive.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    assert_eq!(values[0], 0.0);
    assert_eq!(values[1], 0.0);
    assert_eq!(values[2], f32::MIN);
    let half = additive_mask(&mask, &[2], 4, DType::F16)
      .unwrap()
      .unwrap()
      .to_dtype(DType::F32)
      .unwrap();
    assert_eq!(
      half.flatten_all().unwrap().to_vec1::<f32>().unwrap()[2],
      -65504.0
    );
  }

  #[test]
  fn additive_mask_is_none_without_padding() {
    let mask = Tensor::new(&[[1u32, 1, 1]], &Device::Cpu).unwrap();
    assert!(additive_mask(&mask, &[3], 4, DType::F32).unwrap().is_none());
  }

  #[test]
  fn attention_matches_hand_computation() {
    let q = t(&[1.0, 0.0, 0.0, 1.0], (1, 1, 2, 2));
    let v = t(&[1.0, 2.0, 3.0, 4.0], (1, 1, 2, 2));
    let out = scaled_dot_product(&q, &q, &v, None, 1.0).unwrap();
    let rows = out.flatten_to(2).unwrap().to_vec2::<f32>().unwrap();
    let w = std::f32::consts::E / (std::f32::consts::E + 1.0);
    let expected = [
      [w + 3.0 * (1.0 - w), 2.0 * w + 4.0 * (1.0 - w)],
      [(1.0 - w) + 3.0 * w, 2.0 * (1.0 - w) + 4.0 * w],
    ];
    for (row, want) in rows.iter().zip(expected) {
      for (a, b) in row.iter().zip(want) {
        assert!((a - b).abs() < 1e-5, "{a} vs {b}");
      }
    }
  }

  #[test]
  fn masked_keys_get_no_weight() {
    let q = t(&[1.0, 0.0, 0.0, 1.0], (1, 1, 2, 2));
    let v = t(&[1.0, 2.0, 3.0, 4.0], (1, 1, 2, 2));
    let mask = additive_mask(
      &Tensor::new(&[[1u32, 0]], &Device::Cpu).unwrap(),
      &[1],
      1,
      DType::F32,
    )
    .unwrap()
    .unwrap();
    let out = scaled_dot_product(&q, &q, &v, Some(&mask), 1.0).unwrap();
    let rows = out.flatten_to(2).unwrap().to_vec2::<f32>().unwrap();
    assert_eq!(rows[0], vec![1.0, 2.0]);
    assert_eq!(rows[1], vec![1.0, 2.0]);
  }
}
