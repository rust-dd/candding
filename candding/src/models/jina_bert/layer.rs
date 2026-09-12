use candle_core::Tensor;
use candle_nn::VarBuilder;

use super::attention::JinaBertAttention;
use super::config::JinaBertConfig;
use super::mlp::JinaBertMlp;
use crate::error::Result;
use crate::layers::mask::AttentionMask;

/// The base block shape: the attention stage, then the gated feed-forward, which carries its own residual and
/// norm. `JinaBertLayer.forward` for this shape adds nothing of its own, which is the part that looks wrong until
/// you read `JinaBertGLUMLP` and see the `layernorm(h + x)` at the end of it.
pub struct JinaBertLayer {
  attention: JinaBertAttention,
  mlp: JinaBertMlp,
}

impl JinaBertLayer {
  /// `vb` is `encoder.layer.{i}`.
  pub fn load(config: &JinaBertConfig, vb: VarBuilder) -> Result<Self> {
    Ok(Self {
      attention: JinaBertAttention::load(config, vb.pp("attention"))?,
      mlp: JinaBertMlp::load(config, vb)?,
    })
  }

  pub fn forward(&self, hidden: &Tensor, mask: &AttentionMask) -> Result<Tensor> {
    self.mlp.forward(&self.attention.forward(hidden, mask)?)
  }
}
