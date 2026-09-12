use candle_core::Tensor;
use candle_nn::VarBuilder;

use super::attention::JinaBertAttention;
use super::config::JinaBertConfig;
use super::mlp::JinaBertMlp;
use super::variant::Variant;
use crate::error::Result;
use crate::layers::layer_norm::LayerNorm;
use crate::layers::mask::AttentionMask;

/// The base and QK block shapes are the attention stage and then the gated feed-forward, which carries its own
/// residual and norm. `JinaBertLayer.forward` for those adds nothing of its own, which is the part that looks
/// wrong until you read `JinaBertGLUMLP` and see the `layernorm(h + x)` at the end of it.
pub struct JinaBertLayer {
  attention: JinaBertAttention,
  mlp: JinaBertMlp,
  /// `layer_norm_1` and `layer_norm_2`, `base-code` alone. The repository calls this shape "Pre-Norm" in a
  /// comment and it is not: the layer input is added twice and both norms come after their residual, so it is two
  /// post-LayerNorm stages where the base shape has one. Both are silent if skipped — the block still computes and
  /// every tensor is still read — and what each one costs against the reference is not stated here, because
  /// `base-code` has no reference fixture yet.
  norms: Option<(LayerNorm, LayerNorm)>,
}

impl JinaBertLayer {
  /// `vb` is `encoder.layer.{i}`. `variant` reaches both the attention block, which reads it for the QK norms, and
  /// the feed-forward, which reads its `split_norms` half for the tensor names and the gated half.
  pub fn load(config: &JinaBertConfig, variant: Variant, vb: VarBuilder) -> Result<Self> {
    let norms = match variant.split_norms {
      true => Some((
        LayerNorm::load(
          vb.pp("layer_norm_1"),
          config.hidden_size,
          config.layer_norm_eps,
        )?,
        LayerNorm::load(
          vb.pp("layer_norm_2"),
          config.hidden_size,
          config.layer_norm_eps,
        )?,
      )),
      false => None,
    };
    Ok(Self {
      attention: JinaBertAttention::load(config, variant, vb.pp("attention"))?,
      mlp: JinaBertMlp::load(config, variant.split_norms, vb)?,
      norms,
    })
  }

  /// The split-norm topology is `residual = layer_norm_1(x + attention(x))`, then
  /// `layer_norm_2(residual + mlp(residual))`. The feed-forward consumes `residual`, the `layer_norm_1` output,
  /// which is what makes the reassignment meaningful; `JinaBertLayer.forward` in the pinned modelling file is
  /// `mlp_output = self.mlp(residual)` and not `self.mlp(attention_output)`. Handing it `attended` instead changes
  /// no shape and leaves every tensor read, so it went unguarded until
  /// `the_split_feed_forward_consumes_the_normalized_residual` was written to separate the two without a
  /// checkpoint.
  pub fn forward(&self, hidden: &Tensor, mask: &AttentionMask) -> Result<Tensor> {
    let attended = self.attention.forward(hidden, mask)?;
    let Some((first, second)) = &self.norms else {
      return self.mlp.forward(&attended);
    };
    let residual = first.forward(&(hidden + &attended)?)?;
    let projected = self.mlp.forward(&residual)?;
    Ok(second.forward(&(residual + projected)?)?)
  }
}
