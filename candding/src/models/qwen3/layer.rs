use candle_core::Module;
use candle_core::Tensor;
use candle_nn::Linear;
use candle_nn::VarBuilder;

use super::attention::Qwen3Attention;
use super::config::Qwen3Config;
use crate::error::Result;
use crate::layers::mask::AttentionMask;
use crate::layers::mlp::GatedMlp;
use crate::layers::rms_norm::RmsNorm;
use crate::layers::rms_norm::RmsNormStyle;
use crate::layers::rope::RotaryEmbedding;

pub struct Qwen3Layer<P = Linear> {
  input_layernorm: RmsNorm,
  self_attn: Qwen3Attention<P>,
  post_attention_layernorm: RmsNorm,
  mlp: GatedMlp<P>,
}

impl Qwen3Layer {
  pub fn load(config: &Qwen3Config, vb: VarBuilder) -> Result<Self> {
    let eps = config.rms_norm_eps;
    Ok(Self {
      input_layernorm: RmsNorm::load(
        vb.pp("input_layernorm"),
        config.hidden_size,
        eps,
        RmsNormStyle::Scale,
      )?,
      self_attn: Qwen3Attention::load(config, vb.pp("self_attn"))?,
      post_attention_layernorm: RmsNorm::load(
        vb.pp("post_attention_layernorm"),
        config.hidden_size,
        eps,
        RmsNormStyle::Scale,
      )?,
      mlp: GatedMlp::load(
        vb.pp("mlp"),
        config.hidden_size,
        config.intermediate_size,
        config.hidden_act,
      )?,
    })
  }
}

impl Qwen3Layer<super::gguf::Projection> {
  pub(super) fn load_gguf(
    config: &Qwen3Config,
    layer: &mut super::gguf::LayerWeights,
  ) -> Result<Self> {
    let hidden = config.hidden_size;
    let intermediate = config.intermediate_size;
    Ok(Self {
      input_layernorm: layer.norm("attn_norm", hidden)?,
      self_attn: Qwen3Attention::load_gguf(config, layer)?,
      post_attention_layernorm: layer.norm("ffn_norm", hidden)?,
      mlp: GatedMlp::new(
        layer.projection("ffn_gate", hidden, intermediate)?,
        layer.projection("ffn_up", hidden, intermediate)?,
        layer.projection("ffn_down", intermediate, hidden)?,
        config.hidden_act,
      ),
    })
  }
}

impl<P: Module> Qwen3Layer<P> {
  /// Pre-norm residual block: `h += attn(norm(h)); h += mlp(norm(h))`.
  pub fn forward(
    &self,
    hidden: &Tensor,
    rope: &RotaryEmbedding,
    mask: &AttentionMask,
  ) -> Result<Tensor> {
    let attended = (hidden
      + self
        .self_attn
        .forward(&self.input_layernorm.forward(hidden)?, rope, mask)?)?;
    let inner = self
      .mlp
      .forward(&self.post_attention_layernorm.forward(&attended)?)?;
    Ok((attended + inner)?)
  }
}
