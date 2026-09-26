use candle_core::DType;
use candle_core::Module;
use candle_core::Tensor;
use candle_nn::Embedding;
use candle_nn::VarBuilder;
use candle_nn::embedding;

use super::config::Qwen3Config;
use super::layer::Qwen3Layer;
use crate::error::CanddingError;
use crate::error::Result;
use crate::layers::activation::Activation;
use crate::layers::mask::AttentionMask;
use crate::layers::rms_norm::RmsNorm;
use crate::layers::rms_norm::RmsNormStyle;
use crate::layers::rope::RotaryEmbedding;
use crate::models::Encoder;
use crate::models::EncoderInput;

pub struct Qwen3Model {
  embed_tokens: Embedding,
  layers: Vec<Qwen3Layer>,
  norm: RmsNorm,
  rope: RotaryEmbedding,
  config: Qwen3Config,
}

/// Manual because `RmsNorm`, `RotaryEmbedding` and `Qwen3Layer` don't derive `Debug`; tests need it for `unwrap_err`.
impl std::fmt::Debug for Qwen3Model {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("Qwen3Model").finish_non_exhaustive()
  }
}

impl Qwen3Model {
  /// Accepts the bare tensor names of the Qwen3-Embedding checkpoints and the `model.` prefix of a full causal LM.
  pub fn load(config: Qwen3Config, vb: VarBuilder) -> Result<Self> {
    if config.hidden_act != Activation::Silu {
      return Err(CanddingError::UnsupportedArchitecture(format!(
        "qwen3 with hidden_act {:?}",
        config.hidden_act
      )));
    }
    if config.use_sliding_window {
      return Err(CanddingError::UnsupportedArchitecture(
        "qwen3 with sliding window attention".to_string(),
      ));
    }
    if config.attention_bias {
      return Err(CanddingError::UnsupportedArchitecture(
        "qwen3 with attention bias".to_string(),
      ));
    }
    let vb = if vb.contains_tensor("embed_tokens.weight") {
      vb
    } else {
      vb.pp("model")
    };
    let embed_tokens = embedding(config.vocab_size, config.hidden_size, vb.pp("embed_tokens"))?;
    let layers = (0..config.num_hidden_layers)
      .map(|i| Qwen3Layer::load(&config, vb.pp(format!("layers.{i}"))))
      .collect::<Result<Vec<_>>>()?;
    let norm = RmsNorm::load(
      vb.pp("norm"),
      config.hidden_size,
      config.rms_norm_eps,
      RmsNormStyle::Scale,
    )?;
    let rope = RotaryEmbedding::new(
      config.head_dim,
      config.max_position_embeddings,
      config.rope_theta,
      vb.dtype(),
      vb.device(),
    )?;
    Ok(Self {
      embed_tokens,
      layers,
      norm,
      rope,
      config,
    })
  }

  /// `(vocab, hidden)`: the token embedding table this encoder loaded, exposed so a tied sparse head
  /// (`SpladeTiedSparse`) can read the same tensor instead of loading a second copy of it from the checkpoint's
  /// own `VarBuilder` — at `naver/splade-code-06B`'s own vocabulary that second copy was 593.5 MiB in F32.
  pub(crate) fn embed_tokens(&self) -> &Tensor {
    self.embed_tokens.embeddings()
  }
}

impl Encoder for Qwen3Model {
  /// Causal attention with right padding needs no padding mask: real tokens never see padding, and padded
  /// positions are dropped by last-token pooling. That reasoning holds only for the causal branch. The
  /// bidirectional branch that `naver/splade-code-06B`'s `is_causal: false` selects gets no such guarantee for
  /// free — nothing stops a real token from attending to a padded one except the mask — so it builds
  /// `AttentionMask::padding` from `input.attention_mask` instead of leaving padding for causality to hide.
  fn forward(&self, input: &EncoderInput) -> Result<Tensor> {
    let mut hidden = self.embed_tokens.forward(input.input_ids)?;
    let (_, seq) = input.input_ids.dims2()?;
    let mask = if self.config.is_causal {
      AttentionMask::causal(seq, self.config.head_dim, hidden.dtype(), hidden.device())?
    } else {
      AttentionMask::padding(
        input.attention_mask,
        input.lengths,
        self.config.num_attention_heads,
        self.config.head_dim,
        hidden.dtype(),
      )?
    };
    for layer in &self.layers {
      hidden = layer.forward(&hidden, &self.rope, &mask)?;
    }
    self.norm.forward(&hidden)
  }

  fn hidden_size(&self) -> usize {
    self.config.hidden_size
  }

  fn max_position_embeddings(&self) -> usize {
    self.config.max_position_embeddings
  }

  fn weights_dtype(&self) -> DType {
    self.embed_tokens.embeddings().dtype()
  }
}

#[cfg(test)]
mod tests;
