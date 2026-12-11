use candle_core::DType;
use candle_core::Module;
use candle_core::Tensor;
use candle_nn::Linear;
use candle_nn::VarBuilder;
use candle_nn::linear_no_bias;

use super::attention::T5Attention;
use super::config::T5Config;
use super::precision::ff_output_dtype;
use crate::error::Result;
use crate::layers::mask::AttentionMask;
use crate::layers::rms_norm::RmsNorm;
use crate::layers::rms_norm::RmsNormStyle;

pub(super) struct T5Block {
  attention_norm: RmsNorm,
  attention: T5Attention,
  ff_norm: RmsNorm,
  wi: Linear,
  wo: Linear,
}

impl T5Block {
  pub(super) fn load(config: &T5Config, vb: VarBuilder) -> Result<Self> {
    let norm = |name| {
      RmsNorm::load(
        vb.pp(name),
        config.d_model,
        config.layer_norm_epsilon,
        RmsNormStyle::Scale,
      )
    };
    let ff = vb.pp("layer.1.DenseReluDense");
    Ok(Self {
      attention_norm: norm("layer.0.layer_norm")?,
      attention: T5Attention::load(config, vb.pp("layer.0.SelfAttention"))?,
      ff_norm: norm("layer.1.layer_norm")?,
      wi: linear_no_bias(config.d_model, config.d_ff, ff.pp("wi"))?,
      wo: linear_no_bias(
        config.d_ff,
        config.d_model,
        ff.pp("wo").set_dtype(ff_output_dtype(vb.dtype())),
      )?,
    })
  }

  pub(super) fn forward(&self, hidden: &Tensor, mask: &AttentionMask) -> Result<Tensor> {
    let attended = self
      .attention
      .forward(&self.attention_norm.forward_in_weight_dtype(hidden)?, mask)?;
    let hidden = clamp_half((hidden + attended.to_dtype(hidden.dtype())?)?)?;
    let inner = self
      .wi
      .forward(&self.ff_norm.forward_in_weight_dtype(&hidden)?)?
      .relu()?;
    let output = self
      .wo
      .forward(&inner.to_dtype(self.wo.weight().dtype())?)?;
    clamp_half((hidden.to_dtype(output.dtype())? + output)?)
  }
}

/// Transformers lowers the F16 bound by 1000 for the whole residual when any element overflows.
fn clamp_half(hidden: Tensor) -> Result<Tensor> {
  if hidden.dtype() != DType::F16 {
    return Ok(hidden);
  }
  let bound = hidden
    .abs()?
    .eq(f32::INFINITY)?
    .max_all()?
    .to_dtype(DType::F32)?
    .affine(-1000.0, 65504.0)?
    .to_dtype(DType::F16)?;
  Ok(
    hidden
      .broadcast_maximum(&bound.neg()?)?
      .broadcast_minimum(&bound)?,
  )
}

#[cfg(test)]
mod tests {
  use candle_core::Device;

  use super::*;

  #[test]
  fn an_overflow_lowers_the_bound_for_both_signs_and_every_position() {
    let clamp = |values: &[f32]| {
      let xs = Tensor::new(values, &Device::Cpu)
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap();
      clamp_half(xs)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
    };
    assert_eq!(clamp(&[65504.0, -65504.0]), [65504.0, -65504.0]);
    assert_eq!(
      clamp(&[f32::INFINITY, -65504.0, 1.0]),
      [64512.0, -64512.0, 1.0]
    );
  }
}
