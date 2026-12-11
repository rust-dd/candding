use candle_core::Module;
use candle_core::Tensor;
use candle_nn::Linear;
use candle_nn::VarBuilder;
use candle_nn::linear;

use crate::Result;
use crate::layers::attention::scaled_dot_product;
use crate::layers::mask::AttentionMask;

pub(super) struct ClipAttention {
  query: Linear,
  key: Linear,
  value: Linear,
  output: Linear,
  heads: usize,
  head_dim: usize,
}

impl ClipAttention {
  pub fn load(hidden: usize, heads: usize, vb: VarBuilder) -> Result<Self> {
    Ok(Self {
      query: linear(hidden, hidden, vb.pp("q_proj"))?,
      key: linear(hidden, hidden, vb.pp("k_proj"))?,
      value: linear(hidden, hidden, vb.pp("v_proj"))?,
      output: linear(hidden, hidden, vb.pp("out_proj"))?,
      heads,
      head_dim: hidden / heads,
    })
  }

  pub fn forward(&self, xs: &Tensor, mask: &AttentionMask) -> Result<Tensor> {
    let (batch, seq, hidden) = xs.dims3()?;
    let project = |linear: &Linear| {
      linear
        .forward(xs)?
        .reshape((batch, seq, self.heads, self.head_dim))?
        .transpose(1, 2)?
        .contiguous()
    };
    let query = project(&self.query)?;
    let key = project(&self.key)?;
    let value = project(&self.value)?;
    let scale = 1.0 / (self.head_dim as f64).sqrt();
    let attended = scaled_dot_product(&query, &key, &value, mask, scale)?
      .transpose(1, 2)?
      .reshape((batch, seq, hidden))?;
    Ok(self.output.forward(&attended)?)
  }
}
