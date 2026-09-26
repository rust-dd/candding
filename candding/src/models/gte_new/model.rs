//! The encoder as a whole: an optional `new.` prefix probe, embeddings, `num_hidden_layers` post-norm blocks over
//! one rotary table, no final norm.

use candle_core::DType;
use candle_core::Tensor;
use candle_nn::VarBuilder;

use super::config::GteNewConfig;
use super::embeddings::GteNewEmbeddings;
use super::layer::GteNewLayer;
use crate::error::Result;
use crate::layers::mask::AttentionMask;
use crate::layers::rope::RotaryEmbedding;
use crate::models::Encoder;
use crate::models::EncoderInput;

pub struct GteNewModel {
  embeddings: GteNewEmbeddings,
  layers: Vec<GteNewLayer>,
  rope: RotaryEmbedding,
  config: GteNewConfig,
}

/// Manual because `GteNewEmbeddings`, `GteNewLayer` and `RotaryEmbedding` don't derive `Debug`; the tests need it
/// for `unwrap_err`.
impl std::fmt::Debug for GteNewModel {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("GteNewModel").finish_non_exhaustive()
  }
}

impl GteNewModel {
  /// mGTE's checkpoint carries every tensor under a `new.` prefix; en-v1.5's are bare. The prefix is
  /// `NewPreTrainedModel.base_model_prefix = "new"` showing through because the published mGTE repository is a
  /// `NewForTokenClassification`, whose constructor builds the backbone as `self.new = NewModel(...)`
  /// (`modeling.py:1267`) — the field name, not anything about the classifier head this port does not read, is
  /// why the tensors land under `new.`. `contains_tensor` is the probe: it answers from the checkpoint's own
  /// tensor names, never from `auto_map` or any other config key.
  pub fn load(config: GteNewConfig, vb: VarBuilder) -> Result<Self> {
    let vb = if vb.contains_tensor("new.embeddings.word_embeddings.weight") {
      vb.pp("new")
    } else {
      vb
    };
    config.ensure_supported()?;
    let embeddings = GteNewEmbeddings::load(&config, vb.clone())?;
    let layers = (0..config.num_hidden_layers)
      .map(|i| GteNewLayer::load(&config, vb.pp(format!("encoder.layer.{i}"))))
      .collect::<Result<Vec<_>>>()?;
    let rope = RotaryEmbedding::with_frequency_scale(
      config.head_dim(),
      config.max_position_embeddings,
      config.rope_theta_effective(),
      config.rope_frequency_scale(),
      vb.dtype(),
      vb.device(),
    )?;
    Ok(Self {
      embeddings,
      layers,
      rope,
      config,
    })
  }

  /// `forward` calls this rather than reading `&self.rope` directly so the accessor stays live in a non-test build too; model code carries no `#[cfg(test)]` to exempt it otherwise.
  pub(super) fn rope(&self) -> &RotaryEmbedding {
    &self.rope
  }
}

impl Encoder for GteNewModel {
  /// `EncoderInput::token_type_ids` is ignored: the embeddings decide from the config alone whether a token-type
  /// table exists at all (`GteNewConfig::has_token_types`), and when it does every position reads the same row 0
  /// (`GteNewEmbeddings::forward`'s own doc) rather than anything the caller passes in.
  fn forward(&self, input: &EncoderInput) -> Result<Tensor> {
    let mut hidden = self.embeddings.forward(input.input_ids)?;
    let dtype = hidden.dtype();
    let mask = AttentionMask::padding(
      input.attention_mask,
      input.lengths,
      self.config.num_attention_heads,
      self.config.head_dim(),
      dtype,
    )?;
    for layer in &self.layers {
      hidden = layer.forward(&hidden, &mask, self.rope())?;
    }
    Ok(hidden)
  }

  fn hidden_size(&self) -> usize {
    self.config.hidden_size
  }

  /// The rotary table is built at load to `config.max_position_embeddings` positions, and `RotaryEmbedding::apply`
  /// narrows it to the batch's own sequence length, so a request longer than this errors in that `narrow` rather
  /// than reading out of bounds. Both repositories' `sentence_bert_config.json` says `max_seq_length: 8192`, the
  /// same number `config.json`'s own `max_position_embeddings` carries, so the builder's `.min()` against this
  /// accessor is a no-op for both catalog entries.
  fn max_position_embeddings(&self) -> usize {
    self.config.max_position_embeddings
  }

  fn weights_dtype(&self) -> DType {
    self.embeddings.weights_dtype()
  }
}

#[cfg(test)]
mod tests;
