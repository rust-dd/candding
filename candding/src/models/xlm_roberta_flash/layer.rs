use candle_core::Module;
use candle_core::Tensor;
use candle_nn::Linear;
use candle_nn::VarBuilder;
use candle_nn::linear;

use super::attention::XlmRobertaFlashAttention;
use super::config::XlmRobertaFlashConfig;
use crate::error::Result;
use crate::layers::activation::Activation;
use crate::layers::layer_norm::LayerNorm;
use crate::layers::mask::AttentionMask;
use crate::layers::rope::RotaryEmbedding;

/// A post-norm block, `LayerNorm(x + Sublayer(x))` after attention and after the feed-forward: the checkpoints build
/// `Block(prenorm=False)`, whatever the class default says, and carry no final norm a pre-norm stack would need.
pub struct XlmRobertaFlashLayer {
  attention: XlmRobertaFlashAttention,
  norm1: LayerNorm,
  fc1: Linear,
  activation: Activation,
  fc2: Linear,
  norm2: LayerNorm,
}

impl XlmRobertaFlashLayer {
  /// `vb` is scoped to one layer, e.g. `encoder.layers.{i}`. The feed-forward is `mlp.fc1`/`mlp.fc2`, a plain
  /// two-layer network with a bias on both and no gate tensor (`mlp.py`'s own `Mlp`: `fc2(activation(fc1(x)))`),
  /// unlike `layers::mlp::GatedMlp`'s `down(act(gate(x)) * up(x))` — reading the tensor names rather than
  /// assuming either shape is what rules a gated MLP out here, since `mlp.fc1`/`mlp.fc2` name only two matrices.
  pub fn load(config: &XlmRobertaFlashConfig, vb: VarBuilder) -> Result<Self> {
    Ok(Self {
      attention: XlmRobertaFlashAttention::load(config, vb.pp("mixer"))?,
      norm1: LayerNorm::load(vb.pp("norm1"), config.hidden_size, config.layer_norm_eps)?,
      fc1: linear(
        config.hidden_size,
        config.intermediate_size,
        vb.pp("mlp.fc1"),
      )?,
      activation: config.hidden_act,
      fc2: linear(
        config.intermediate_size,
        config.hidden_size,
        vb.pp("mlp.fc2"),
      )?,
      norm2: LayerNorm::load(vb.pp("norm2"), config.hidden_size, config.layer_norm_eps)?,
    })
  }

  pub fn forward(
    &self,
    hidden: &Tensor,
    mask: &AttentionMask,
    rope: Option<&RotaryEmbedding>,
  ) -> Result<Tensor> {
    let attended = self.attention.forward(hidden, mask, rope)?;
    let hidden = self.norm1.forward(&(attended + hidden)?)?;
    let inner = self.activation.forward(&self.fc1.forward(&hidden)?)?;
    let mlp_out = self.fc2.forward(&inner)?;
    Ok(self.norm2.forward(&(mlp_out + hidden)?)?)
  }
}
