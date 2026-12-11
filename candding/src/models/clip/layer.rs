use candle_core::Module;
use candle_core::Tensor;
use candle_nn::Linear;
use candle_nn::VarBuilder;
use candle_nn::linear;

use super::attention::ClipAttention;
use super::config::LayerConfig;
use crate::CanddingError;
use crate::Result;
use crate::layers::activation::Activation;
use crate::layers::layer_norm::LayerNorm;
use crate::layers::mask::AttentionMask;

type Normalize = fn(&LayerNorm, &Tensor) -> candle_core::Result<Tensor>;

struct ClipLayer {
  attention: ClipAttention,
  attention_norm: LayerNorm,
  mlp_norm: LayerNorm,
  fc1: Linear,
  fc2: Linear,
  activation: Activation,
}

impl ClipLayer {
  fn forward(&self, hidden: &Tensor, mask: &AttentionMask, normalize: Normalize) -> Result<Tensor> {
    let attended = self
      .attention
      .forward(&normalize(&self.attention_norm, hidden)?, mask)?;
    let hidden = (hidden + attended)?;
    let intermediate = self.fc1.forward(&normalize(&self.mlp_norm, &hidden)?)?;
    let output = self.fc2.forward(&self.activation.forward(&intermediate)?)?;
    Ok((hidden + output)?)
  }
}

pub(crate) struct ClipTransformer {
  layers: Vec<ClipLayer>,
}

impl ClipTransformer {
  pub fn load(
    config: &LayerConfig,
    hidden: usize,
    heads: usize,
    intermediate: usize,
    vb: VarBuilder,
  ) -> Result<Self> {
    if hidden == 0 || heads == 0 || !hidden.is_multiple_of(heads) || intermediate == 0 {
      return Err(CanddingError::UnsupportedArchitecture(format!(
        "CLIP transformer dimensions hidden_size={hidden}, num_attention_heads={heads}, intermediate_size={intermediate}"
      )));
    }
    let layers = (0..config.num_hidden_layers)
      .map(|index| {
        let vb = vb.pp(format!("encoder.layers.{index}"));
        Ok(ClipLayer {
          attention: ClipAttention::load(hidden, heads, vb.pp("self_attn"))?,
          attention_norm: LayerNorm::load(vb.pp("layer_norm1"), hidden, config.layer_norm_eps)?,
          mlp_norm: LayerNorm::load(vb.pp("layer_norm2"), hidden, config.layer_norm_eps)?,
          fc1: linear(hidden, intermediate, vb.pp("mlp.fc1"))?,
          fc2: linear(intermediate, hidden, vb.pp("mlp.fc2"))?,
          activation: config.hidden_act,
        })
      })
      .collect::<Result<Vec<_>>>()?;
    Ok(Self { layers })
  }

  pub fn forward(&self, hidden: Tensor, mask: &AttentionMask) -> Result<Tensor> {
    self.forward_with_norm(hidden, mask, LayerNorm::forward)
  }

  pub fn forward_with_norm(
    &self,
    mut hidden: Tensor,
    mask: &AttentionMask,
    normalize: Normalize,
  ) -> Result<Tensor> {
    for layer in &self.layers {
      hidden = layer.forward(&hidden, mask, normalize)?;
    }
    Ok(hidden)
  }
}
