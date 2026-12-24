use candle_core::Tensor;
use candle_nn::VarBuilder;

use super::config::XlmRobertaFlashConfig;
use super::lora::LoraSpec;
use super::lora::Projection;
use crate::error::Result;
use crate::layers::attention::scaled_dot_product;
use crate::layers::mask::AttentionMask;
use crate::layers::rope::RotaryEmbedding;

/// Multi-head attention over one fused, biased `Wqkv`, with rotary `q` and `k` under the rotary scheme.
pub struct XlmRobertaFlashAttention {
  q: Projection,
  k: Projection,
  v: Projection,
  out: Projection,
  heads: usize,
  head_dim: usize,
  scale: f64,
}

impl XlmRobertaFlashAttention {
  /// The fused Wqkv stores all query rows, then all key rows, then all value rows.
  pub fn load(
    config: &XlmRobertaFlashConfig,
    vb: VarBuilder,
    lora: Option<LoraSpec>,
  ) -> Result<Self> {
    let hidden = config.hidden_size;
    let qkv = Projection::load(hidden, 3 * hidden, vb.pp("Wqkv"), lora)?;
    Ok(Self {
      q: qkv.rows(0, hidden)?,
      k: qkv.rows(hidden, hidden)?,
      v: qkv.rows(2 * hidden, hidden)?,
      out: Projection::load(hidden, hidden, vb.pp("out_proj"), lora)?,
      heads: config.num_attention_heads,
      head_dim: config.head_dim(),
      scale: 1.0 / (config.head_dim() as f64).sqrt(),
    })
  }

  /// Rotary positions run `0..seq` in every row, as in the reference; `rope` is `None` under the absolute scheme.
  pub fn forward(
    &self,
    hidden: &Tensor,
    mask: &AttentionMask,
    rope: Option<&RotaryEmbedding>,
    task: Option<usize>,
  ) -> Result<Tensor> {
    let (batch, seq, _) = hidden.dims3()?;
    let split = |xs: Tensor| -> Result<Tensor> {
      Ok(
        xs.reshape((batch, seq, self.heads, self.head_dim))?
          .transpose(1, 2)?
          .contiguous()?,
      )
    };
    let q = split(self.q.forward(hidden, task)?)?;
    let k = split(self.k.forward(hidden, task)?)?;
    let v = split(self.v.forward(hidden, task)?)?;
    let (q, k) = match rope {
      Some(rope) => rope.apply(&q, &k)?,
      None => (q, k),
    };
    let context = scaled_dot_product(&q, &k, &v, mask, self.scale)?
      .transpose(1, 2)?
      .reshape((batch, seq, self.heads * self.head_dim))?;
    self.out.forward(&context, task)
  }
}
