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
  matmul_attention(q, k, v, mask, scale).map(|(context, _weights)| context)
}

/// The matmul path `scaled_dot_product` falls back to when candle's fused Metal kernel does not apply. This is the
/// only place either function's softmax weights exist as a value: `scaled_dot_product` discards them after this
/// returns, and `scaled_dot_product_with_weights` hands back this function's result with nothing removed. Sharing
/// this body is what makes the two impossible to drift apart — there is exactly one matmul-path formula, not one
/// per caller.
fn matmul_attention(
  q: &Tensor,
  k: &Tensor,
  v: &Tensor,
  mask: &AttentionMask,
  scale: f64,
) -> Result<(Tensor, Tensor)> {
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
  let weights = softmax_last_dim(&scores)?;
  let context = weights.matmul(&v.contiguous()?)?;
  Ok((context, weights))
}

/// Sibling of `scaled_dot_product` for the one caller that needs the softmax weights themselves rather than only
/// the context they produce: the last BERT layer's attention row a sparse head reads
/// (`BertAttention::forward_with_weights`). candle's fused Metal kernel returns only a context tensor and exposes
/// no way to read the softmax it computes internally, so there is no fused implementation of this signature to
/// call — this always takes the matmul path above, on every device and every head size. That is the deliberate
/// cost of calling this function instead of `scaled_dot_product`: paid only by whatever calls this one, never by
/// the families that keep calling the other.
pub fn scaled_dot_product_with_weights(
  q: &Tensor,
  k: &Tensor,
  v: &Tensor,
  mask: &AttentionMask,
  scale: f64,
) -> Result<(Tensor, Tensor)> {
  matmul_attention(q, k, v, mask, scale)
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
mod tests;
