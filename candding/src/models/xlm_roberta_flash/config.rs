use serde::Deserialize;

use super::position::PositionScheme;
use crate::error::CanddingError;
use crate::error::Result;
use crate::layers::activation::Activation;

/// Defaults mirror upstream's `XLMRobertaFlashConfig`; `type_vocab_size`, `max_position_embeddings` and
/// `position_embedding_type` have none, since a guess there would silently change the model.
#[derive(Clone, Debug, Deserialize)]
pub struct XlmRobertaFlashConfig {
  pub vocab_size: usize,
  pub hidden_size: usize,
  pub num_hidden_layers: usize,
  pub num_attention_heads: usize,
  pub intermediate_size: usize,
  pub type_vocab_size: usize,
  pub max_position_embeddings: usize,
  #[serde(default = "default_eps")]
  pub layer_norm_eps: f64,
  /// `None` when absent: the two implementation repositories default it differently (`rotary`, `absolute`),
  /// so the load checks it against the registry entry's scheme instead.
  #[serde(default)]
  pub position_embedding_type: Option<String>,
  /// Position ids start after this id; both implementation repositories default it to 1.
  #[serde(default = "default_pad_token_id")]
  pub pad_token_id: usize,
  #[serde(default = "default_rotary_base")]
  pub rotary_emb_base: f64,
  #[serde(default = "default_act")]
  pub hidden_act: Activation,
  /// Non-null only for a sibling checkpoint that trains LoRA adapters; refused, since merged weights would load under
  /// the plain tensor names and silently return the base model's embeddings.
  #[serde(default)]
  pub lora_adaptations: Option<serde_json::Value>,
  /// Refused: `true` expects a trained adapter on top of the base weights, which this family cannot apply.
  #[serde(default)]
  pub load_trained_adapters: bool,
  /// Refused: a Matryoshka checkpoint (jina-embeddings-v3) would load and silently return the base width.
  #[serde(default)]
  pub matryoshka_dimensions: Option<serde_json::Value>,
}

fn default_eps() -> f64 {
  1e-5
}

fn default_pad_token_id() -> usize {
  1
}

fn default_rotary_base() -> f64 {
  10_000.0
}

/// Not an upstream default: every published checkpoint declares the erf GELU.
fn default_act() -> Activation {
  Activation::Gelu
}

impl XlmRobertaFlashConfig {
  pub fn head_dim(&self) -> usize {
    self.hidden_size / self.num_attention_heads
  }

  /// The first position id of a learned table, as `XlmRobertaConfig::position_offset` numbers it.
  pub fn position_offset(&self) -> u32 {
    self.pad_token_id as u32 + 1
  }

  /// The longest sequence a learned table can index: 1026 rows carry 1024 positions.
  pub fn sequence_limit(&self) -> usize {
    self
      .max_position_embeddings
      .saturating_sub(self.pad_token_id + 1)
  }

  /// Refuses a `position_embedding_type` other than `rotary` or `absolute`, and a config that names
  /// `lora_adaptations`, `load_trained_adapters` or `matryoshka_dimensions`, which this struct would otherwise ignore.
  pub fn ensure_supported(&self) -> Result<()> {
    if let Some(value) = self.position_embedding_type.as_deref()
      && PositionScheme::from_config(value).is_none()
    {
      return Err(CanddingError::UnsupportedArchitecture(format!(
        "xlm-roberta-flash with {value} position embeddings"
      )));
    }
    if self.lora_adaptations.is_some() || self.load_trained_adapters {
      return Err(CanddingError::UnsupportedArchitecture(
        "xlm-roberta-flash with a LoRA adaptation declared (lora_adaptations/load_trained_adapters)"
          .to_string(),
      ));
    }
    if self.matryoshka_dimensions.is_some() {
      return Err(CanddingError::UnsupportedArchitecture(
        "xlm-roberta-flash with matryoshka_dimensions declared".to_string(),
      ));
    }
    Ok(())
  }
}

#[cfg(test)]
mod tests;
