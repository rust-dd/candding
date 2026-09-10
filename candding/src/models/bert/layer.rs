use candle_core::Module;
use candle_core::Tensor;
use candle_nn::LayerNorm;
use candle_nn::LayerNormConfig;
use candle_nn::Linear;
use candle_nn::VarBuilder;
use candle_nn::layer_norm;
use candle_nn::linear;

use super::attention::BertAttention;
use super::config::BertConfig;
use crate::error::Result;
use crate::layers::activation::Activation;
use crate::layers::mask::AttentionMask;

pub struct BertLayer {
  attention: BertAttention,
  intermediate: Linear,
  activation: Activation,
  output: Linear,
  layer_norm: LayerNorm,
}

impl BertLayer {
  pub fn load(config: &BertConfig, vb: VarBuilder) -> Result<Self> {
    let norm_config = LayerNormConfig {
      eps: config.layer_norm_eps,
      ..Default::default()
    };
    Ok(Self {
      attention: BertAttention::load(config, vb.pp("attention"))?,
      intermediate: linear(
        config.hidden_size,
        config.intermediate_size,
        vb.pp("intermediate.dense"),
      )?,
      activation: config.hidden_act,
      output: linear(
        config.intermediate_size,
        config.hidden_size,
        vb.pp("output.dense"),
      )?,
      layer_norm: layer_norm(config.hidden_size, norm_config, vb.pp("output.LayerNorm"))?,
    })
  }

  pub fn forward(&self, hidden: &Tensor, mask: &AttentionMask) -> Result<Tensor> {
    let attended = self.attention.forward(hidden, mask)?;
    let inner = self
      .activation
      .forward(&self.intermediate.forward(&attended)?)?;
    let projected = self.output.forward(&inner)?;
    Ok(self.layer_norm.forward(&(projected + attended)?)?)
  }
}
