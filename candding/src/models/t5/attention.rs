use candle_core::Module;
use candle_core::Tensor;
use candle_nn::Linear;
use candle_nn::VarBuilder;
use candle_nn::linear_no_bias;

use super::config::T5Config;
use crate::error::Result;
use crate::layers::attention::scaled_dot_product;
use crate::layers::mask::AttentionMask;

pub(super) struct T5Attention {
  q: Linear,
  k: Linear,
  v: Linear,
  o: Linear,
  heads: usize,
  head_dim: usize,
}

impl T5Attention {
  pub(super) fn load(config: &T5Config, vb: VarBuilder) -> Result<Self> {
    let inner = config.num_heads * config.d_kv;
    Ok(Self {
      q: linear_no_bias(config.d_model, inner, vb.pp("q"))?,
      k: linear_no_bias(config.d_model, inner, vb.pp("k"))?,
      v: linear_no_bias(config.d_model, inner, vb.pp("v"))?,
      o: linear_no_bias(inner, config.d_model, vb.pp("o"))?,
      heads: config.num_heads,
      head_dim: config.d_kv,
    })
  }

  pub(super) fn forward(&self, hidden: &Tensor, mask: &AttentionMask) -> Result<Tensor> {
    let (batch, seq, _) = hidden.dims3()?;
    let project = |linear: &Linear| {
      linear
        .forward(hidden)?
        .reshape((batch, seq, self.heads, self.head_dim))?
        .transpose(1, 2)?
        .contiguous()
    };
    let (q, k, v) = (project(&self.q)?, project(&self.k)?, project(&self.v)?);
    // T5 learns the scale in its projections. The relative position and padding terms enter through the mask.
    let context = scaled_dot_product(&q, &k, &v, mask, 1.0)?
      .transpose(1, 2)?
      .reshape((batch, seq, self.heads * self.head_dim))?;
    Ok(self.o.forward(&context)?)
  }
}
