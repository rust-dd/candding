//! Masked scaled dot-product attention shared by every family, with grouped-query support.

use candle_core::DType;
use candle_core::Device;
use candle_core::Result;
use candle_core::Tensor;
use candle_nn::ops::softmax_last_dim;

use crate::layers::mask::AttentionMask;

/// Head sizes candle's Metal kernel accepts. candle also lists 512, but rejects it for F32 full attention (the tile exceeds Metal's 32 KB threadgroup memory), so candding leaves 512 out and uses the matmul path there.
const SDPA_HEAD_DIMS: &[usize] = &[32, 64, 72, 80, 96, 128, 256];

/// An F32 tile is twice the size of a half-precision one, and at a head size of 256 the query tile alone claims the
/// whole 32 KB a threadgroup gets, so Metal refuses to build the pipeline. EmbeddingGemma's 256-wide heads hit this
/// as `Failed to create pipeline`, so F32 stops at 128 and takes the matmul path above it.
const SDPA_F32_MAX_HEAD_DIM: usize = 128;

/// The device-free half of the rule, so it can be asserted anywhere: the kernel's head sizes, minus the F32 tiles
/// that do not fit a threadgroup.
fn sdpa_accepts(head_dim: usize, dtype: DType) -> bool {
  SDPA_HEAD_DIMS.contains(&head_dim) && (dtype != DType::F32 || head_dim <= SDPA_F32_MAX_HEAD_DIM)
}

/// True when candle's Metal SDPA kernel accepts this device, head size and dtype; every other combination takes the
/// matmul path below.
pub(crate) fn metal_sdpa_applies(device: &Device, head_dim: usize, dtype: DType) -> bool {
  device.is_metal() && sdpa_accepts(head_dim, dtype)
}

/// `q` is `(batch, heads, seq, head_dim)`; `k` and `v` are `(batch, kv_heads, seq, head_dim)` with `heads` a
/// multiple of `kv_heads`. The mask is added after scaling; on Metal the kernel takes the mask and the causal flag.
pub fn scaled_dot_product(
  q: &Tensor,
  k: &Tensor,
  v: &Tensor,
  mask: &AttentionMask,
  scale: f64,
) -> Result<Tensor> {
  let head_dim = q.dim(3)?;
  if metal_sdpa_applies(q.device(), head_dim, q.dtype()) {
    return candle_nn::ops::sdpa(
      &q.contiguous()?,
      &k.contiguous()?,
      &v.contiguous()?,
      mask.additive(),
      mask.is_causal(),
      scale as f32,
      1.0,
    );
  }
  debug_assert!(
    mask.additive().is_some() || !mask.is_causal(),
    "a causal mask without a tensor reached the matmul path"
  );
  let (heads, kv_heads) = (q.dim(1)?, k.dim(1)?);
  if heads % kv_heads != 0 {
    candle_core::bail!("{heads} query heads are not a multiple of {kv_heads} kv heads");
  }
  let groups = heads / kv_heads;
  let k = repeat_kv(k, groups)?;
  let v = repeat_kv(v, groups)?;
  let scores = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * scale)?;
  let scores = match mask.additive() {
    Some(additive) => scores.broadcast_add(additive)?,
    None => scores,
  };
  softmax_last_dim(&scores)?.matmul(&v.contiguous()?)
}

/// Tiles the kv heads to the query heads for the matmul path, kv head `h` serving query heads `h·groups..(h+1)·groups`.
pub(crate) fn repeat_kv(xs: &Tensor, groups: usize) -> Result<Tensor> {
  if groups == 1 {
    return Ok(xs.clone());
  }
  let (batch, kv_heads, seq, head_dim) = xs.dims4()?;
  xs.unsqueeze(2)?
    .expand((batch, kv_heads, groups, seq, head_dim))?
    .reshape((batch, kv_heads * groups, seq, head_dim))
}

/// Splits a fused `(3 * hidden, hidden)` projection into query, key and value along its rows: rows `0..hidden`
/// are the query for every head, `hidden..2*hidden` the key, `2*hidden..3*hidden` the value — `three` outermost.
/// Reading it per head instead — as `(heads, three, head_dim)` — would produce a tensor of the same shape whose
/// every projection mixes the three, with nothing about its shape or norm to say so.
pub fn split_fused_qkv(weight: &Tensor, hidden: usize) -> Result<(Tensor, Tensor, Tensor)> {
  let q = weight.narrow(0, 0, hidden)?.contiguous()?;
  let k = weight.narrow(0, hidden, hidden)?.contiguous()?;
  let v = weight.narrow(0, 2 * hidden, hidden)?.contiguous()?;
  Ok((q, k, v))
}

#[cfg(test)]
mod tests {
  use candle_core::Device;

  use super::*;

  fn t(data: &[f32], shape: (usize, usize, usize, usize)) -> Tensor {
    Tensor::from_slice(data, shape, &Device::Cpu).unwrap()
  }

  fn max_diff(a: &Tensor, b: &Tensor) -> f32 {
    (a - b)
      .unwrap()
      .abs()
      .unwrap()
      .flatten_all()
      .unwrap()
      .max(0)
      .unwrap()
      .to_scalar::<f32>()
      .unwrap()
  }

  fn values(t: &Tensor) -> Vec<f32> {
    t.flatten_all().unwrap().to_vec1::<f32>().unwrap()
  }

  /// One query against keys scoring `0` and `ln 3`: softmax is `[0.25, 0.75]`.
  #[test]
  fn attention_matches_hand_computation() {
    let q = t(&[1.0, 0.0], (1, 1, 1, 2));
    let k = t(&[0.0, 0.0, 3f32.ln(), 0.0], (1, 1, 2, 2));
    let v = t(&[1.0, 0.0, 0.0, 1.0], (1, 1, 2, 2));
    let out = values(&scaled_dot_product(&q, &k, &v, &AttentionMask::none(), 1.0).unwrap());
    assert!(
      (out[0] - 0.25).abs() < 1e-6 && (out[1] - 0.75).abs() < 1e-6,
      "{out:?}"
    );
  }

  #[test]
  fn masked_keys_get_no_weight() {
    let q = t(&[1.0, 0.0], (1, 1, 1, 2));
    let k = t(&[0.0, 0.0, 3f32.ln(), 0.0], (1, 1, 2, 2));
    let v = t(&[1.0, 0.0, 0.0, 1.0], (1, 1, 2, 2));
    let attention_mask = Tensor::new(&[[1u32, 0]], &Device::Cpu).unwrap();
    let mask = AttentionMask::padding(&attention_mask, &[1], 1, 2, DType::F32).unwrap();
    let out = values(&scaled_dot_product(&q, &k, &v, &mask, 1.0).unwrap());
    assert!(
      (out[0] - 1.0).abs() < 1e-6 && out[1].abs() < 1e-6,
      "{out:?}"
    );
  }

  /// The additive term is added to the scaled scores, not to the raw ones. Scores of `[0, 2·ln 3]` at scale 0.5
  /// with an additive `[0, ln 3]` leave logits `[0, 2·ln 3]` and weights `[0.1, 0.9]`; adding before the scale
  /// would scale the additive term too, leaving `[0, 1.5·ln 3]` and `[0.1612, 0.8388]`. The two orders agree for
  /// every term this crate built before MPNet, because zero and a floor survive a scale either way; MPNet's learned
  /// bias does not, and adding it before the scale costs cosine 0.7056 against the reference. This pins the matmul
  /// path only: candle's Metal kernel takes the mask and the scale separately and applies its own order, which the
  /// Metal golden runs are what cover.
  #[test]
  fn the_additive_term_is_added_after_the_scale() {
    let q = t(&[1.0, 0.0, 0.0, 0.0], (1, 1, 2, 2));
    let k = t(&[0.0, 0.0, 2.0 * 3f32.ln(), 0.0], (1, 1, 2, 2));
    let v = t(&[1.0, 0.0, 0.0, 1.0], (1, 1, 2, 2));
    let bias = t(&[0.0, 3f32.ln(), 0.0, 0.0], (1, 1, 2, 2));
    let attention_mask = Tensor::new(&[[1u32, 1]], &Device::Cpu).unwrap();
    let mask =
      AttentionMask::padding_with_bias(&attention_mask, &[2], &bias, 1, 2, DType::F32).unwrap();
    let out = values(&scaled_dot_product(&q, &k, &v, &mask, 0.5).unwrap());
    assert!(
      (out[0] - 0.1).abs() < 1e-6 && (out[1] - 0.9).abs() < 1e-6,
      "{out:?}"
    );
  }

  #[test]
  fn repeat_kv_tiles_each_kv_head_for_its_group() {
    let k = t(&[1.0, 2.0], (1, 2, 1, 1));
    assert_eq!(values(&repeat_kv(&k, 2).unwrap()), vec![1.0, 1.0, 2.0, 2.0]);
    assert_eq!(repeat_kv(&k, 1).unwrap().dims(), &[1, 2, 1, 1]);
  }

  #[test]
  fn metal_sdpa_applies_only_for_metal_and_listed_head_sizes() {
    assert!(!metal_sdpa_applies(&Device::Cpu, 128, DType::F32));
    assert!(!metal_sdpa_applies(&Device::Cpu, 256, DType::F16));
  }

  /// EmbeddingGemma's 256-wide heads are the case that matters: the kernel takes them in a half dtype and cannot
  /// build an F32 pipeline for them.
  #[test]
  fn the_kernel_takes_wide_heads_only_in_a_half_dtype() {
    assert!(sdpa_accepts(256, DType::F16) && sdpa_accepts(256, DType::BF16));
    assert!(!sdpa_accepts(256, DType::F32));
    assert!(sdpa_accepts(128, DType::F32) && sdpa_accepts(64, DType::F32));
    assert!(!sdpa_accepts(512, DType::BF16) && !sdpa_accepts(40, DType::F16));
  }

  #[test]
  fn grouped_query_matches_explicitly_repeated_heads() {
    let q = Tensor::randn(0f32, 1.0, (2, 4, 3, 8), &Device::Cpu).unwrap();
    let k = Tensor::randn(0f32, 1.0, (2, 2, 3, 8), &Device::Cpu).unwrap();
    let v = Tensor::randn(0f32, 1.0, (2, 2, 3, 8), &Device::Cpu).unwrap();
    let grouped = scaled_dot_product(&q, &k, &v, &AttentionMask::none(), 0.5).unwrap();
    let full = scaled_dot_product(
      &q,
      &repeat_kv(&k, 2).unwrap(),
      &repeat_kv(&v, 2).unwrap(),
      &AttentionMask::none(),
      0.5,
    )
    .unwrap();
    assert!(max_diff(&grouped, &full) < 1e-6);
    assert_eq!(grouped.dims(), &[2, 4, 3, 8]);
  }

  #[test]
  fn scaled_dot_product_rejects_head_counts_that_do_not_divide() {
    let q = Tensor::randn(0f32, 1.0, (1, 4, 2, 8), &Device::Cpu).unwrap();
    let k = Tensor::randn(0f32, 1.0, (1, 3, 2, 8), &Device::Cpu).unwrap();
    let v = Tensor::randn(0f32, 1.0, (1, 3, 2, 8), &Device::Cpu).unwrap();
    let err = scaled_dot_product(&q, &k, &v, &AttentionMask::none(), 1.0).unwrap_err();
    let message = err.to_string();
    assert!(
      message.contains("4 query heads") && message.contains("3 kv heads"),
      "{message}"
    );
  }

  /// Values are one-hot per position, so the output shows which keys each position could see.
  #[test]
  fn causal_attention_sees_only_the_past() {
    let q = Tensor::randn(0f32, 1.0, (1, 1, 3, 4), &Device::Cpu).unwrap();
    let k = Tensor::randn(0f32, 1.0, (1, 1, 3, 4), &Device::Cpu).unwrap();
    let v = t(
      &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
      (1, 1, 3, 4),
    );
    let mask = AttentionMask::causal(3, 4, DType::F32, &Device::Cpu).unwrap();
    let rows = scaled_dot_product(&q, &k, &v, &mask, 0.5)
      .unwrap()
      .squeeze(0)
      .unwrap()
      .squeeze(0)
      .unwrap()
      .to_vec2::<f32>()
      .unwrap();
    assert!(
      (rows[0][0] - 1.0).abs() < 1e-6 && rows[0][1].abs() < 1e-6 && rows[0][2].abs() < 1e-6,
      "position 0 attends to key 0 only: {:?}",
      rows[0]
    );
    assert!(
      rows[1][2].abs() < 1e-6,
      "position 1 must not see key 2: {:?}",
      rows[1]
    );
  }

  /// A fused `(three, heads, head_dim)` projection has `three` outermost: rows `0..H` are the query for every
  /// head, `H..2H` the key, `2H..3H` the value. Reading it per head — `(heads, three, head_dim)` — is a tensor of
  /// the same shape whose every projection mixes the three, and nothing about the output's shape or norm says so.
  /// A fused matrix whose three blocks are 1, 2 and 3 must hand back constant blocks in that order.
  #[test]
  fn the_fused_projection_splits_into_query_key_value_along_its_rows() {
    let fused = Tensor::from_slice(
      &[1f32, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0],
      (6, 2),
      &Device::Cpu,
    )
    .unwrap();
    let (q, k, v) = split_fused_qkv(&fused, 2).unwrap();
    assert_eq!(
      q.to_vec2::<f32>().unwrap(),
      vec![vec![1.0, 1.0], vec![1.0, 1.0]]
    );
    assert_eq!(
      k.to_vec2::<f32>().unwrap(),
      vec![vec![2.0, 2.0], vec![2.0, 2.0]]
    );
    assert_eq!(
      v.to_vec2::<f32>().unwrap(),
      vec![vec![3.0, 3.0], vec![3.0, 3.0]]
    );
  }
}
