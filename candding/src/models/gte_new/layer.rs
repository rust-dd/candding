//! One post-norm block with two residuals, `h = attn_ln(h + attn(h))` then `h = mlp_ln(h + mlp(h))`.

use candle_core::DType;
use candle_core::Tensor;
use candle_nn::VarBuilder;

use super::attention::GteNewAttention;
use super::config::GteNewConfig;
use super::mlp::GteNewMlp;
use crate::error::Result;
use crate::layers::layer_norm::LayerNorm;
use crate::layers::mask::AttentionMask;
use crate::layers::rope::RotaryEmbedding;

pub struct GteNewLayer {
  attention: GteNewAttention,
  attn_ln: LayerNorm,
  mlp: GteNewMlp,
  mlp_ln: LayerNorm,
}

impl GteNewLayer {
  /// `vb` is `encoder.layer.{i}`; `attn_ln` and `mlp_ln` sit directly under it, not inside `attention.` or `mlp.`.
  pub fn load(config: &GteNewConfig, vb: VarBuilder) -> Result<Self> {
    let hidden = config.hidden_size;
    Ok(Self {
      attention: GteNewAttention::load(config, vb.clone())?,
      attn_ln: LayerNorm::load(vb.pp("attn_ln"), hidden, config.layer_norm_eps)?,
      mlp: GteNewMlp::load(config, vb.clone())?,
      mlp_ln: LayerNorm::load(vb.pp("mlp_ln"), hidden, config.layer_norm_eps)?,
    })
  }

  pub fn forward(
    &self,
    hidden: &Tensor,
    mask: &AttentionMask,
    rope: &RotaryEmbedding,
    residual_dtype: DType,
  ) -> Result<Tensor> {
    let attended = self.attention.forward(hidden, mask, rope)?;
    let hidden = add_and_normalize(&self.attn_ln, hidden, &attended, residual_dtype)?;
    let projected = self.mlp.forward(&hidden)?;
    add_and_normalize(&self.mlp_ln, &hidden, &projected, residual_dtype)
  }
}

fn add_and_normalize(
  norm: &LayerNorm,
  hidden: &Tensor,
  branch: &Tensor,
  dtype: DType,
) -> Result<Tensor> {
  let sum = (branch.to_dtype(dtype)? + hidden.to_dtype(dtype)?)?;
  Ok(norm.forward(&sum)?.to_dtype(hidden.dtype())?)
}
