use serde::Deserialize;

use super::bias::NUM_BUCKETS;
use crate::error::CanddingError;
use crate::error::Result;
use crate::layers::activation::Activation;

/// `MPNetEmbeddings.__init__` sets `self.padding_idx = 1` as a literal rather than from `config.pad_token_id`, and
/// `create_position_ids_from_input_ids` numbers the first real token `padding_idx + 1`. Following the config
/// instead would only ever differ for a checkpoint whose `pad_token_id` is not 1, where following it would be the
/// wrong answer rather than the right one; a config test records that the catalog's only MPNet agrees.
pub(super) const PADDING_IDX: u32 = 1;
pub(super) const POSITION_OFFSET: u32 = PADDING_IDX + 1;

/// Declared standalone rather than `#[serde(flatten)]`ed over `BertConfig`, and the reason is specific rather than
/// stylistic: `BertConfig::type_vocab_size` carries a default of 2 and would silently supply a token-type table to
/// an architecture that has none. `serde` ignores the surrounding `bos_token_id`, `hidden_dropout_prob`,
/// `initializer_range` and the rest, as it already does for the other families.
#[derive(Clone, Debug, Deserialize)]
pub struct MPNetConfig {
  pub vocab_size: usize,
  pub hidden_size: usize,
  pub num_hidden_layers: usize,
  pub num_attention_heads: usize,
  pub intermediate_size: usize,
  #[serde(default = "default_act")]
  pub hidden_act: Activation,
  pub max_position_embeddings: usize,
  #[serde(default = "default_eps")]
  pub layer_norm_eps: f64,
  #[serde(default = "default_num_buckets")]
  pub relative_attention_num_buckets: usize,
  /// Read only so a test can record that it equals `PADDING_IDX`; the numbering does not consult it.
  #[serde(default = "default_pad_token_id")]
  pub pad_token_id: usize,
}

fn default_act() -> Activation {
  Activation::Gelu
}

/// `transformers`' `MPNetConfig` default. Every catalog checkpoint declares 1e-5 and that is the value used.
fn default_eps() -> f64 {
  1e-12
}

fn default_num_buckets() -> usize {
  NUM_BUCKETS
}

fn default_pad_token_id() -> usize {
  PADDING_IDX as usize
}

impl MPNetConfig {
  pub fn head_dim(&self) -> usize {
    self.hidden_size / self.num_attention_heads
  }

  /// The longest sequence the position table can index. The numbering skips row 0 and the padding row, so 514 rows
  /// carry 512 positions, which is what `Encoder::max_position_embeddings` returns and what the builder caps
  /// `max_length` with. Returning 514 would let a caller ask for a length whose last position id is 515.
  pub fn sequence_limit(&self) -> usize {
    self
      .max_position_embeddings
      .saturating_sub(POSITION_OFFSET as usize)
  }

  /// The reference buckets with `relative_position_bucket`'s default arguments and sizes the table from the config,
  /// and the two agree only because this checkpoint declares 32. A wider table would produce different buckets from
  /// the reference with no error anywhere, so it is refused here instead.
  pub fn ensure_supported(&self) -> Result<()> {
    if self.relative_attention_num_buckets != NUM_BUCKETS {
      return Err(CanddingError::UnsupportedArchitecture(format!(
        "mpnet with {} relative attention buckets",
        self.relative_attention_num_buckets
      )));
    }
    Ok(())
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::error::CanddingError;
  use crate::layers::activation::Activation;

  /// `sentence-transformers/all-mpnet-base-v2`'s `config.json`, byte for byte apart from the removed
  /// `_name_or_path`. Note what is absent: there is no `type_vocab_size` and no `position_embedding_type`.
  const ALL_MPNET_BASE_V2: &str = r#"{
    "architectures": ["MPNetForMaskedLM"],
    "attention_probs_dropout_prob": 0.1,
    "bos_token_id": 0,
    "eos_token_id": 2,
    "hidden_act": "gelu",
    "hidden_dropout_prob": 0.1,
    "hidden_size": 768,
    "initializer_range": 0.02,
    "intermediate_size": 3072,
    "layer_norm_eps": 1e-05,
    "max_position_embeddings": 514,
    "model_type": "mpnet",
    "num_attention_heads": 12,
    "num_hidden_layers": 12,
    "pad_token_id": 1,
    "relative_attention_num_buckets": 32,
    "transformers_version": "4.8.2",
    "vocab_size": 30527
  }"#;

  #[test]
  fn reads_the_published_config() {
    let config: MPNetConfig = serde_json::from_str(ALL_MPNET_BASE_V2).unwrap();
    assert_eq!(config.vocab_size, 30527);
    assert_eq!(config.hidden_size, 768);
    assert_eq!(config.num_hidden_layers, 12);
    assert_eq!(config.num_attention_heads, 12);
    assert_eq!(config.intermediate_size, 3072);
    assert_eq!(config.hidden_act, Activation::Gelu);
    assert_eq!(config.max_position_embeddings, 514);
    assert_eq!(config.layer_norm_eps, 1e-5);
    assert_eq!(config.relative_attention_num_buckets, 32);
    assert_eq!(config.head_dim(), 64);
  }

  /// The table has `padding_idx + 1` rows before the first real position, so 514 rows carry 512 positions. The
  /// builder caps `max_length` at `Encoder::max_position_embeddings()`, which returns this; the two `min` lines
  /// record the arithmetic that produces 512 from a request of 600 and 200 from a request of 200.
  #[test]
  fn the_sequence_limit_drops_the_position_offset() {
    let config: MPNetConfig = serde_json::from_str(ALL_MPNET_BASE_V2).unwrap();
    assert_eq!(config.sequence_limit(), 512);
    assert_eq!(600usize.min(config.sequence_limit()), 512);
    assert_eq!(200usize.min(config.sequence_limit()), 200);
  }

  /// `MPNetEmbeddings.__init__` sets `self.padding_idx = 1` as a literal rather than reading
  /// `config.pad_token_id`, so this family numbers from the literal too. The config value is read only so this
  /// assertion can record that the two agree for the catalog's only MPNet, rather than assuming they do.
  #[test]
  fn the_pad_token_id_agrees_with_the_literal_the_numbering_uses() {
    let config: MPNetConfig = serde_json::from_str(ALL_MPNET_BASE_V2).unwrap();
    assert_eq!(config.pad_token_id as u32, PADDING_IDX);
    assert_eq!(POSITION_OFFSET, PADDING_IDX + 1);
  }

  /// MPNet has no token-type table at all: `MPNetConfig` has no such field, `MPNetEmbeddings` builds no
  /// `token_type_embeddings` and the safetensors header has no such tensor. Flattening `BertConfig` here would
  /// have supplied a defaulted `type_vocab_size` of 2 for an architecture that has none, which is why this config
  /// is declared standalone. A stray value in the JSON is ignored rather than honoured.
  #[test]
  fn a_token_type_field_is_ignored_rather_than_honoured() {
    assert!(!ALL_MPNET_BASE_V2.contains("type_vocab_size"));
    let with_field = ALL_MPNET_BASE_V2.replace(
      "\"vocab_size\": 30527",
      "\"type_vocab_size\": 2,\n    \"vocab_size\": 30527",
    );
    let config: MPNetConfig = serde_json::from_str(&with_field).unwrap();
    assert_eq!(config.vocab_size, 30527);
  }

  /// The defaults are `transformers`' `MPNetConfig`'s own: `layer_norm_eps` 1e-12, which every catalog checkpoint
  /// overrides with 1e-5, `relative_attention_num_buckets` 32 and `pad_token_id` 1.
  #[test]
  fn the_optional_fields_default_to_the_reference_config_values() {
    let stripped = ALL_MPNET_BASE_V2
      .replace("\"hidden_act\": \"gelu\",", "")
      .replace("\"layer_norm_eps\": 1e-05,", "")
      .replace("\"pad_token_id\": 1,", "")
      .replace("\"relative_attention_num_buckets\": 32,", "");
    let config: MPNetConfig = serde_json::from_str(&stripped).unwrap();
    assert_eq!(config.hidden_act, Activation::Gelu);
    assert_eq!(config.layer_norm_eps, 1e-12);
    assert_eq!(config.relative_attention_num_buckets, 32);
    assert_eq!(config.pad_token_id, 1);
  }

  /// The reference sizes the bias table from the config and then buckets with the literal 32 and 128, which are
  /// `relative_position_bucket`'s own default arguments; `compute_position_bias` passes neither. The two readings
  /// coincide only because this checkpoint declares 32. A checkpoint that declared 64 would load a 64-row table
  /// and the reference would still use half of it, so candding refuses it at load rather than producing different
  /// buckets from the reference with no error anywhere.
  #[test]
  fn only_thirty_two_buckets_are_supported() {
    let supported: MPNetConfig = serde_json::from_str(ALL_MPNET_BASE_V2).unwrap();
    supported.ensure_supported().unwrap();
    let wide: MPNetConfig = serde_json::from_str(&ALL_MPNET_BASE_V2.replace(
      "\"relative_attention_num_buckets\": 32",
      "\"relative_attention_num_buckets\": 64",
    ))
    .unwrap();
    let err = wide.ensure_supported().unwrap_err();
    assert!(
      matches!(err, CanddingError::UnsupportedArchitecture(ref m) if m.contains("64")),
      "{err}"
    );
  }
}
