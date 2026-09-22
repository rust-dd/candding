use serde::Deserialize;

use crate::error::CanddingError;
use crate::error::Result;
use crate::layers::activation::Activation;

/// Read from a checkpoint's `config.json`. Defaults mirror `XLMRobertaFlashConfig`'s own Python class defaults
/// (`configuration_xlm_roberta.py`, `jinaai/xlm-roberta-flash-implementation` at
/// `bd55a5ec8e6c0fb1d6c26efb4b6a4a74ce8a88d3`), not invented values; each is cited on its own default function
/// below. `type_vocab_size` and `max_position_embeddings` have no default at all: the porting skill's own GTE
/// `new` pitfall is a config field whose absence and whose presence-at-zero mean different things, and the only
/// safe reading of either is the checkpoint's own declared value, never a guess.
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
  #[serde(default = "default_position_embedding_type")]
  pub position_embedding_type: String,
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

/// `configuration_xlm_roberta.py`: `position_embedding_type: str = "rotary"`.
fn default_position_embedding_type() -> String {
  "rotary".to_string()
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

  /// The checkpoint this family ports carries no learned position table at all: no `position_embeddings.weight`
  /// tensor anywhere in its safetensors header (confirmed by a direct range read of the header, not inferred),
  /// and `modeling_xlm_roberta.py`'s own `XLMRobertaModel.__init__` explains why — it builds `XLMRobertaEmbeddings`
  /// with `max_position_embeddings=-1` for anything other than `"absolute"`, which skips constructing
  /// `self.position_embeddings` at all. `"alibi"` is the third value the reference's own config class documents;
  /// candding implements neither it nor `"absolute"` for this family, only the `"rotary"` every checkpoint ported
  /// here so far declares.
  ///
  /// Checks three more fields beside `position_embedding_type`, all of which this family's config class publishes
  /// and this struct otherwise silently discards (serde ignores unknown fields): `lora_adaptations`,
  /// `load_trained_adapters` and `matryoshka_dimensions`, each explained at its own field above. A sibling
  /// checkpoint that declares one of the three would still be a valid `"rotary"` config and pass the check above,
  /// then be stopped only by incidental tensor naming rather than by a guard that actually means to catch it —
  /// the gap `.superpowers/sdd/phase-4b-review.md` (I4) names directly; this closes it.
  pub fn ensure_supported(&self) -> Result<()> {
    if self.position_embedding_type != "rotary" {
      return Err(CanddingError::UnsupportedArchitecture(format!(
        "xlm-roberta-flash with {} position embeddings",
        self.position_embedding_type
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
mod tests {
  use super::*;

  /// `jinaai/jina-colbert-v2`'s own `config.json`, fetched in full (`curl -s
  /// https://huggingface.co/jinaai/jina-colbert-v2/raw/main/config.json`) and transcribed byte for byte: every
  /// field this struct reads, plus the ones it does not (`auto_map`, `lora_*`, …), to prove the extra fields do
  /// not break deserialization. `model_type` is absent from the real file, not trimmed here for the test: this
  /// checkpoint has none.
  const JINA_COLBERT_V2: &str = r#"{
    "_name_or_path": "jinaai/jina-embeddings-v3-xlm-large-pairs-vol5",
    "architectures": ["HF_ColBERT"],
    "attention_probs_dropout_prob": 0.1,
    "auto_map": {
      "AutoConfig": "jinaai/xlm-roberta-flash-implementation--configuration_xlm_roberta.XLMRobertaFlashConfig",
      "AutoModel": "jinaai/xlm-roberta-flash-implementation--modeling_xlm_roberta.XLMRobertaModel"
    },
    "bos_token_id": 0,
    "classifier_dropout": null,
    "emb_pooler": null,
    "eos_token_id": 2,
    "hidden_act": "gelu",
    "hidden_dropout_prob": 0.1,
    "hidden_size": 1024,
    "initializer_range": 0.02,
    "intermediate_size": 4096,
    "layer_norm_eps": 1e-05,
    "load_trained_adapters": false,
    "lora_adaptations": null,
    "lora_alpha": 1,
    "lora_rank": 4,
    "matryoshka_dimensions": null,
    "max_position_embeddings": 8194,
    "num_attention_heads": 16,
    "num_hidden_layers": 24,
    "output_past": true,
    "pad_token_id": 1,
    "position_embedding_type": "rotary",
    "rotary_emb_base": 10000.0,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.43.2",
    "truncate_dim": null,
    "type_vocab_size": 1,
    "use_cache": true,
    "use_flash_attn": true,
    "vocab_size": 250004
  }"#;

  #[test]
  fn reads_the_checkpoints_own_config_json() {
    let config: XlmRobertaFlashConfig = serde_json::from_str(JINA_COLBERT_V2).unwrap();
    assert_eq!(config.vocab_size, 250_004);
    assert_eq!(config.hidden_size, 1024);
    assert_eq!(config.num_hidden_layers, 24);
    assert_eq!(config.num_attention_heads, 16);
    assert_eq!(config.intermediate_size, 4096);
    assert_eq!(config.type_vocab_size, 1);
    assert_eq!(config.max_position_embeddings, 8194);
    assert_eq!(config.layer_norm_eps, 1e-5);
    assert_eq!(config.position_embedding_type, "rotary");
    assert_eq!(config.rotary_emb_base, 10_000.0);
    assert_eq!(config.hidden_act, Activation::Gelu);
    assert_eq!(config.head_dim(), 64);
    assert!(
      config.lora_adaptations.is_none(),
      "the published file names null"
    );
    assert!(
      !config.load_trained_adapters,
      "the published file names false"
    );
    assert!(
      config.matryoshka_dimensions.is_none(),
      "the published file names null"
    );
    config.ensure_supported().unwrap();
  }

  #[test]
  fn rotary_is_the_only_supported_position_scheme() {
    let mut config: XlmRobertaFlashConfig = serde_json::from_str(JINA_COLBERT_V2).unwrap();
    config.ensure_supported().unwrap();
    for other in ["absolute", "alibi"] {
      config.position_embedding_type = other.to_string();
      let err = config.ensure_supported().unwrap_err();
      assert!(
        matches!(err, CanddingError::UnsupportedArchitecture(ref m) if m.contains(other)),
        "{err}"
      );
    }
  }

  /// `.superpowers/sdd/phase-4b-review.md`, I4's own failure scenario: `jinaai/jina-embeddings-v3` — this
  /// checkpoint's own `_name_or_path` — is the base of a family whose config class publishes `lora_adaptations`/
  /// `load_trained_adapters`/`matryoshka_dimensions`, none of which `rotary_is_the_only_supported_position_scheme`
  /// above reads. A sibling that declares one still carries `position_embedding_type: "rotary"` (every checkpoint
  /// in this family does), so without this guard it would pass that check and be stopped only by incidental
  /// tensor naming — position_embedding_type alone is not enough.
  #[test]
  fn a_declared_lora_adaptation_is_refused_even_with_rotary_positions() {
    let mut config: XlmRobertaFlashConfig = serde_json::from_str(JINA_COLBERT_V2).unwrap();
    assert_eq!(config.position_embedding_type, "rotary");
    config.lora_adaptations = Some(serde_json::json!(["adapter"]));
    let err = config.ensure_supported().unwrap_err();
    assert!(
      matches!(err, CanddingError::UnsupportedArchitecture(_)),
      "{err}"
    );
  }

  /// Refused on its own, independent of `lora_adaptations`: either field alone already means this loader's plain
  /// tensor read would silently skip a step the checkpoint's own config says to take.
  #[test]
  fn load_trained_adapters_true_is_refused_on_its_own() {
    let mut config: XlmRobertaFlashConfig = serde_json::from_str(JINA_COLBERT_V2).unwrap();
    assert!(config.lora_adaptations.is_none());
    config.load_trained_adapters = true;
    let err = config.ensure_supported().unwrap_err();
    assert!(
      matches!(err, CanddingError::UnsupportedArchitecture(_)),
      "{err}"
    );
  }

  #[test]
  fn declared_matryoshka_dimensions_are_refused() {
    let mut config: XlmRobertaFlashConfig = serde_json::from_str(JINA_COLBERT_V2).unwrap();
    config.matryoshka_dimensions = Some(serde_json::json!([64, 128, 256]));
    let err = config.ensure_supported().unwrap_err();
    assert!(
      matches!(err, CanddingError::UnsupportedArchitecture(_)),
      "{err}"
    );
  }

  /// A config that omits every field with a default still loads, at the values the upstream Python class itself
  /// defaults them to.
  #[test]
  fn the_four_defaultable_fields_match_the_upstream_config_class() {
    let stripped = JINA_COLBERT_V2
      .replace("\"layer_norm_eps\": 1e-05,", "")
      .replace("\"position_embedding_type\": \"rotary\",", "")
      .replace("\"rotary_emb_base\": 10000.0,", "")
      .replace("\"hidden_act\": \"gelu\",", "");
    let config: XlmRobertaFlashConfig = serde_json::from_str(&stripped).unwrap();
    assert_eq!(config.layer_norm_eps, 1e-5);
    assert_eq!(config.position_embedding_type, "rotary");
    assert_eq!(config.rotary_emb_base, 10_000.0);
    assert_eq!(config.hidden_act, Activation::Gelu);
    config.ensure_supported().unwrap();
  }
}
