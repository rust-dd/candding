//! Multi-head attention over one fused `Wqkv` projection, split into query, key and value; a bias-free output
//! projection; rotary embeddings applied to `q` and `k` before the scaled dot-product.

use candle_core::Module;
use candle_core::Tensor;
use candle_nn::Linear;
use candle_nn::VarBuilder;
use candle_nn::linear_no_bias;

use super::config::NomicBertConfig;
use crate::error::Result;
use crate::layers::attention::scaled_dot_product;
use crate::layers::mask::AttentionMask;
use crate::layers::rope::RotaryEmbedding;

/// Splits the fused `(3*hidden, hidden)` `Wqkv` projection into query, key and value along its rows: rows
/// `0..hidden` are the query for every head, `hidden..2*hidden` the key, `2*hidden..3*hidden` the value. Reading
/// it per head instead — as `(heads, three, head_dim)` — would produce a tensor of the same shape whose every
/// projection mixes the three, with nothing about its shape or norm to say so.
pub(super) fn split_qkv(fused: &Tensor, hidden: usize) -> Result<(Tensor, Tensor, Tensor)> {
  let q = fused.narrow(0, 0, hidden)?.contiguous()?;
  let k = fused.narrow(0, hidden, hidden)?.contiguous()?;
  let v = fused.narrow(0, 2 * hidden, hidden)?.contiguous()?;
  Ok((q, k, v))
}

/// One fused `Wqkv` projection split into three, a bias-free output projection, and the scale `1 / sqrt(head_dim)`.
pub struct NomicBertAttention {
  q: Linear,
  k: Linear,
  v: Linear,
  out: Linear,
  heads: usize,
  head_dim: usize,
  scale: f64,
}

impl NomicBertAttention {
  /// `vb` is `encoder.layers.{i}`. The fused `Wqkv` weight is read through `linear_no_bias` (its own random init
  /// matters for the model's unit tests, which build a checkpoint-free instance) and then split into three.
  pub fn load(config: &NomicBertConfig, vb: VarBuilder) -> Result<Self> {
    let hidden = config.n_embd;
    let fused = linear_no_bias(hidden, 3 * hidden, vb.pp("attn.Wqkv"))?;
    let (q, k, v) = split_qkv(fused.weight(), hidden)?;
    Ok(Self {
      q: Linear::new(q, None),
      k: Linear::new(k, None),
      v: Linear::new(v, None),
      out: linear_no_bias(hidden, hidden, vb.pp("attn.out_proj"))?,
      heads: config.n_head,
      head_dim: config.head_dim(),
      scale: 1.0 / (config.head_dim() as f64).sqrt(),
    })
  }

  /// `hidden` is `(batch, seq, hidden)`: projects to query/key/value, splits into heads, rotates the query and
  /// key, runs scaled dot-product attention, merges the heads back and projects out.
  pub fn forward(
    &self,
    hidden: &Tensor,
    mask: &AttentionMask,
    rope: &RotaryEmbedding,
  ) -> Result<Tensor> {
    let (batch, seq, _) = hidden.dims3()?;
    let split = |xs: Tensor| -> Result<Tensor> {
      Ok(
        xs.reshape((batch, seq, self.heads, self.head_dim))?
          .transpose(1, 2)?
          .contiguous()?,
      )
    };
    let q = split(self.q.forward(hidden)?)?;
    let k = split(self.k.forward(hidden)?)?;
    let v = split(self.v.forward(hidden)?)?;
    let (q, k) = rope.apply(&q, &k)?;
    let context = scaled_dot_product(&q, &k, &v, mask, self.scale)?
      .transpose(1, 2)?
      .reshape((batch, seq, self.heads * self.head_dim))?;
    Ok(self.out.forward(&context)?)
  }
}

#[cfg(test)]
mod tests {
  use candle_core::Device;

  use super::*;

  /// `Wqkv.weight` is `(three, heads, head_dim)` with `three` outermost: rows `0..H` are the query for every head,
  /// `H..2H` the key, `2H..3H` the value. Reading it per head — `(heads, three, head_dim)` — is a tensor of the
  /// same shape whose every projection mixes the three, and nothing about the output's shape or norm says so. A
  /// fused matrix whose three blocks are 1, 2 and 3 must hand back constant blocks in that order.
  #[test]
  fn the_fused_projection_splits_into_query_key_value_along_its_rows() {
    let fused = Tensor::from_slice(
      &[1f32, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0],
      (6, 2),
      &Device::Cpu,
    )
    .unwrap();
    let (q, k, v) = split_qkv(&fused, 2).unwrap();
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
