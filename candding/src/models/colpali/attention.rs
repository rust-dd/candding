use candle_core::Tensor;
use candle_nn::Linear;
use candle_nn::VarBuilder;
use candle_nn::linear_b;
use candle_nn::rotary_emb::rope;

use super::config::TextConfig;
use super::gemma::project;
use crate::Result;
use crate::layers::attention::scaled_dot_product;
use crate::layers::mask::AttentionMask;

pub(super) struct GemmaAttention {
  q: Linear,
  k: Linear,
  v: Linear,
  out: Linear,
  heads: usize,
  kv_heads: usize,
  head_dim: usize,
}

impl GemmaAttention {
  pub fn load(config: &TextConfig, vb: VarBuilder) -> Result<Self> {
    let hidden = config.hidden_size;
    let head_dim = config.head_dim;
    let heads = config.num_attention_heads;
    let kv_heads = config.num_key_value_heads;
    let linear = |input, output, name| linear_b(input, output, config.attention_bias, vb.pp(name));
    Ok(Self {
      q: linear(hidden, heads * head_dim, "q_proj")?,
      k: linear(hidden, kv_heads * head_dim, "k_proj")?,
      v: linear(hidden, kv_heads * head_dim, "v_proj")?,
      out: linear(heads * head_dim, hidden, "o_proj")?,
      heads,
      kv_heads,
      head_dim,
    })
  }

  pub fn forward(
    &self,
    hidden: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    mask: &AttentionMask,
  ) -> Result<Tensor> {
    let (batch, seq, _) = hidden.dims3()?;
    let split = |projection: &Linear, heads| {
      project(projection, hidden)?
        .reshape((batch, seq, heads, self.head_dim))?
        .transpose(1, 2)?
        .contiguous()
    };
    let q = rope(&split(&self.q, self.heads)?, cos, sin)?;
    let k = rope(&split(&self.k, self.kv_heads)?, cos, sin)?;
    let v = split(&self.v, self.kv_heads)?;
    let attended = scaled_dot_product(&q, &k, &v, mask, (self.head_dim as f64).sqrt().recip())?
      .transpose(1, 2)?
      .reshape((batch, seq, self.heads * self.head_dim))?;
    Ok(project(&self.out, &attended)?)
  }
}
