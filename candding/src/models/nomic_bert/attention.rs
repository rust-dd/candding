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
use crate::layers::attention::split_fused_qkv;
use crate::layers::mask::AttentionMask;
use crate::layers::rope::RotaryEmbedding;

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
    let (q, k, v) = split_fused_qkv(fused.weight(), hidden)?;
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
