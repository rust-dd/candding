use candle_core::Module;
use candle_core::Tensor;
use candle_nn::Linear;
use candle_nn::VarBuilder;
use candle_nn::linear;
use candle_nn::linear_no_bias;

use super::config::VisionConfig;
use super::rotary::VisionRotary;
use crate::Result;
use crate::layers::attention::scaled_dot_product;
use crate::layers::layer_norm::LayerNorm;
use crate::layers::mask::AttentionMask;

pub(super) const NORM_EPS: f64 = 1e-6;

struct Attention {
  query: Linear,
  key: Linear,
  value: Linear,
  inner_norm: LayerNorm,
  output: Linear,
  heads: usize,
  head_width: usize,
}

impl Attention {
  fn load(c: &VisionConfig, vb: VarBuilder) -> Result<Self> {
    let width = c.width;
    // EVA stores the query and value biases directly under attn, outside their projections.
    let projection = |name, bias| -> Result<Linear> {
      Ok(Linear::new(
        vb.get((width, width), name)?,
        Some(vb.get(width, bias)?),
      ))
    };
    Ok(Self {
      query: projection("q_proj.weight", "q_bias")?,
      key: linear_no_bias(width, width, vb.pp("k_proj"))?,
      value: projection("v_proj.weight", "v_bias")?,
      inner_norm: LayerNorm::load(vb.pp("inner_attn_ln"), width, NORM_EPS)?,
      output: linear(width, width, vb.pp("proj"))?,
      heads: width / c.head_width,
      head_width: c.head_width,
    })
  }

  fn forward(&self, xs: &Tensor, rope: &VisionRotary) -> Result<Tensor> {
    let (batch, seq, width) = xs.dims3()?;
    let project = |linear: &Linear| {
      linear
        .forward(xs)?
        .reshape((batch, seq, self.heads, self.head_width))?
        .transpose(1, 2)
    };
    let query = rope.apply(&project(&self.query)?)?;
    let key = rope.apply(&project(&self.key)?)?;
    let value = project(&self.value)?.contiguous()?;
    let scale = 1.0 / (self.head_width as f64).sqrt();
    let context = scaled_dot_product(&query, &key, &value, &AttentionMask::none(), scale)?
      .transpose(1, 2)?
      .reshape((batch, seq, width))?;
    Ok(self.output.forward(&self.inner_norm.forward(&context)?)?)
  }
}

pub(super) struct VisionLayer {
  attention_norm: LayerNorm,
  attention: Attention,
  mlp_norm: LayerNorm,
  gate: Linear,
  up: Linear,
  inner_norm: LayerNorm,
  down: Linear,
}

impl VisionLayer {
  pub(super) fn load(c: &VisionConfig, vb: VarBuilder) -> Result<Self> {
    let width = c.width;
    let inner = c.intermediate_size();
    Ok(Self {
      attention_norm: LayerNorm::load(vb.pp("norm1"), width, NORM_EPS)?,
      attention: Attention::load(c, vb.pp("attn"))?,
      mlp_norm: LayerNorm::load(vb.pp("norm2"), width, NORM_EPS)?,
      gate: linear(width, inner, vb.pp("mlp.w1"))?,
      up: linear(width, inner, vb.pp("mlp.w2"))?,
      inner_norm: LayerNorm::load(vb.pp("mlp.ffn_ln"), inner, NORM_EPS)?,
      down: linear(inner, width, vb.pp("mlp.w3"))?,
    })
  }

  pub(super) fn forward(&self, xs: &Tensor, rope: &VisionRotary) -> Result<Tensor> {
    let hidden = (xs
      + self
        .attention
        .forward(&self.attention_norm.forward(xs)?, rope)?)?;
    let normed = self.mlp_norm.forward(&hidden)?;
    let gated = (self.gate.forward(&normed)?.silu()? * self.up.forward(&normed)?)?;
    Ok((hidden + self.down.forward(&self.inner_norm.forward(&gated)?)?)?)
  }
}
