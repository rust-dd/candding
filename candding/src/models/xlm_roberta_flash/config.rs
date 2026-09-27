use serde::Deserialize;

use super::position::PositionScheme;
use crate::error::CanddingError;
use crate::error::Result;
use crate::layers::activation::Activation;

/// Read from a checkpoint's `config.json`. Defaults mirror `XLMRobertaFlashConfig`'s own Python class defaults
/// (`configuration_xlm_roberta.py`, `jinaai/xlm-roberta-flash-implementation` at
/// `bd55a5ec8e6c0fb1d6c26efb4b6a4a74ce8a88d3`), not invented values; each is cited on its own default function
/// below. `type_vocab_size` and `max_position_embeddings` have no default at all: the porting skill's own GTE
/// `new` pitfall is a config field whose absence and whose presence-at-zero mean different things, and the only
/// safe reading of either is the checkpoint's own declared value, never a guess. `position_embedding_type` has none
/// either, because the family's two implementation repositories default it differently (`PositionScheme`).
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
  /// The position scheme `config.json` names, `None` when it names none: `configuration_xlm_roberta.py` defaults it to
  /// `"rotary"` in `jinaai/xlm-roberta-flash-implementation` (line 28) and to `"absolute"` in
  /// `jinaai/jina-reranker-v2-base-multilingual` (line 22), so an absent value is not read as either.
  /// `XlmRobertaFlashModel::load` compares it with the registry entry's scheme (`PositionScheme::resolve`).
  #[serde(default)]
  pub position_embedding_type: Option<String>,
  /// The id a learned position table's numbering starts after: every other id reads rows `pad_token_id + 1` onward,
  /// and this id reads row `pad_token_id`. Both implementation repositories' configuration classes default it to 1,
  /// and both published files name 1.
  #[serde(default = "default_pad_token_id")]
  pub pad_token_id: usize,
  #[serde(default = "default_rotary_base")]
  pub rotary_emb_base: f64,
  #[serde(default = "default_act")]
  pub hidden_act: Activation,
  /// Non-null only for a sibling checkpoint from this same remote-code family that trains a LoRA adapter over the
  /// base weights (`jinaai/jina-embeddings-v3`'s own siblings publish one; `jinaai/jina-colbert-v2`'s own file,
  /// above, publishes `null`). `ensure_supported` refuses a config that names one, alongside `load_trained_
  /// adapters`: a merged-weights export would still carry the plain `mixer.Wqkv.weight` tensor names this
  /// family's loader reads, and would load and silently return the base checkpoint's embeddings rather than the
  /// adapted ones, with no diagnostic (`.superpowers/sdd/phase-4b-review.md`, I4).
  #[serde(default)]
  pub lora_adaptations: Option<serde_json::Value>,
  /// Paired with `lora_adaptations`, refused independently of it: `true` means this checkpoint's own loader is
  /// expected to apply a trained adapter on top of the base weights it reads, which this family's plain tensor
  /// read has no code path for at all.
  #[serde(default)]
  pub load_trained_adapters: bool,
  /// Non-null only for a sibling checkpoint that publishes multiple Matryoshka-truncated output widths
  /// (`jinaai/jina-embeddings-v3`'s own convention). Refused for the same reason as the two fields above: this
  /// family's loader reads `MultiVectorConventions::projection_out` from the registry's own declared number, with
  /// no code path that would ever truncate to one of these dimensions instead, so a checkpoint that declares them
  /// would load and silently return the base width.
  #[serde(default)]
  pub matryoshka_dimensions: Option<serde_json::Value>,
}

/// `configuration_xlm_roberta.py`: `layer_norm_eps: float = 1e-05`.
fn default_eps() -> f64 {
  1e-5
}

/// `configuration_xlm_roberta.py` in both implementation repositories: `pad_token_id=1`.
fn default_pad_token_id() -> usize {
  1
}

/// `configuration_xlm_roberta.py`: `rotary_emb_base: float = 10000.0`, the same number `rotary.py`'s own
/// `RotaryEmbedding.__init__` defaults `base` to.
fn default_rotary_base() -> f64 {
  10_000.0
}

/// `modeling_xlm_roberta.py`'s `XLMRobertaModel.__init__` asserts `hidden_act` is one of four GELU spellings;
/// every published checkpoint of this family so far declares the plain, erf-based one.
fn default_act() -> Activation {
  Activation::Gelu
}

impl XlmRobertaFlashConfig {
  /// Never a separate config field for this family: `mha.py`'s own `MHA.__init__` computes
  /// `self.head_dim = self.embed_dim // num_heads`, unconditionally.
  pub fn head_dim(&self) -> usize {
    self.hidden_size / self.num_attention_heads
  }

  /// The position ids of a learned table start here: `nn.Embedding(..., padding_idx)` reserves the rows up to and
  /// including the padding id, the numbering `models::xlm_roberta::XlmRobertaConfig::position_offset` states.
  pub fn position_offset(&self) -> u32 {
    self.pad_token_id as u32 + 1
  }

  /// The longest sequence a learned table can index: its `max_position_embeddings` rows less the `pad_token_id + 1`
  /// the numbering skips, so 1026 rows carry 1024 positions and a 1025th id reads past the table.
  pub fn sequence_limit(&self) -> usize {
    self
      .max_position_embeddings
      .saturating_sub(self.pad_token_id + 1)
  }

  /// Refuses a `position_embedding_type` this family does not implement. `rotary` and `absolute` load
  /// (`PositionScheme`); `alibi`, the third value the reference's own configuration class documents, does not.
  /// Whether the scheme `config.json` names is the one the checkpoint's entry declares is `PositionScheme::resolve`'s
  /// question, asked when the model loads.
  ///
  /// Checks three more fields beside `position_embedding_type`, all of which this family's config class publishes
  /// and this struct otherwise silently discards (serde ignores unknown fields): `lora_adaptations`,
  /// `load_trained_adapters` and `matryoshka_dimensions`, each explained at its own field above. A sibling
  /// checkpoint that declares one of the three would still be a valid config for its scheme and pass the check
  /// above, then be stopped only by incidental tensor naming rather than by a guard that actually means to catch it
  /// — the gap `.superpowers/sdd/phase-4b-review.md` (I4) names directly; this closes it.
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
