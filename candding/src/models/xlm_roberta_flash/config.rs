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
  pub fn ensure_supported(&self) -> Result<()> {
    if self.position_embedding_type != "rotary" {
      return Err(CanddingError::UnsupportedArchitecture(format!(
        "xlm-roberta-flash with {} position embeddings",
        self.position_embedding_type
      )));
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
