use serde::Deserialize;

use crate::layers::activation::Activation;

#[derive(Clone, Debug, Deserialize)]
pub struct Qwen3Config {
  pub vocab_size: usize,
  pub hidden_size: usize,
  pub num_hidden_layers: usize,
  pub num_attention_heads: usize,
  pub num_key_value_heads: usize,
  pub head_dim: usize,
  pub intermediate_size: usize,
  #[serde(default = "default_act")]
  pub hidden_act: Activation,
  pub max_position_embeddings: usize,
  #[serde(default = "default_eps")]
  pub rms_norm_eps: f64,
  #[serde(default = "default_theta")]
  pub rope_theta: f64,
  #[serde(default)]
  pub attention_bias: bool,
  #[serde(default)]
  pub use_sliding_window: bool,
  /// `naver/splade-code-06B` is the first catalog checkpoint to declare this key, and it sets it to `false` to ask
  /// for bidirectional attention in place of causal decoding. Every checkpoint shipped before it never carried the
  /// key at all, so the default has to stay `true`: that is what keeps their deserialized meaning, and therefore
  /// their forward pass, unchanged by this field existing.
  ///
  /// This field is read for every Qwen3 checkpoint, dense or sparse — it is not a sparse-only switch. A local
  /// directory's own `config.json` declaring `"is_causal": false` selects the same bidirectional branch
  /// (`Qwen3Model::forward`) for a *dense* Qwen3-Embedding-style model too, including one the registry pools by
  /// `Pooling::LastToken`: the last position is then no longer the one token that attended to the whole
  /// sequence under causal decoding, since every position now attends to every other one, and nothing here
  /// refuses that combination or warns about it. None of the three registered `Qwen/Qwen3-Embedding-*` entries
  /// carries this key at all, so they cannot reach that branch; a local checkpoint is the only way to.
  #[serde(default = "default_is_causal")]
  pub is_causal: bool,
  /// Whether the output projection is the token embedding table itself. transformers' `Qwen3Config` defaults it to
  /// `false`; the Qwen3 rerankers declare it, `true` for the 0.6B and 4B and `false` for the 8B, which publishes a
  /// separate `lm_head.weight` (`.superpowers/sdd/phase-5b-facts.md` §7). Only the logit-score head reads it.
  #[serde(default)]
  pub tie_word_embeddings: bool,
}

fn default_act() -> Activation {
  Activation::Silu
}

fn default_eps() -> f64 {
  1e-6
}

fn default_theta() -> f64 {
  1_000_000.0
}

fn default_is_causal() -> bool {
  true
}

#[cfg(test)]
mod tests {
  use super::*;

  const MINIMAL: &str = r#"{
    "vocab_size": 32,
    "hidden_size": 16,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 4,
    "intermediate_size": 32,
    "max_position_embeddings": 16
  }"#;

  /// Every Qwen3 checkpoint shipped before `naver/splade-code-06B` never declared `is_causal` at all; a config
  /// missing the key must still deserialize to the causal behaviour those checkpoints were built and verified
  /// against, or their meaning silently changes underneath them.
  #[test]
  fn is_causal_defaults_to_true_when_the_key_is_absent() {
    let config: Qwen3Config = serde_json::from_str(MINIMAL).unwrap();
    assert!(config.is_causal);
  }

  /// `naver/splade-code-06B`'s own `config.json` carries `"is_causal": false` explicitly; deserialization has to
  /// read the value rather than fall back to the default every earlier checkpoint relies on.
  #[test]
  fn is_causal_parses_false_when_present() {
    let json = MINIMAL.replacen('}', r#", "is_causal": false}"#, 1);
    let config: Qwen3Config = serde_json::from_str(&json).unwrap();
    assert!(!config.is_causal);
  }

  /// A config that does not declare `tie_word_embeddings` is untied, transformers' own default, and one that does
  /// is read.
  #[test]
  fn tie_word_embeddings_defaults_to_false_and_is_read_when_present() {
    let config: Qwen3Config = serde_json::from_str(MINIMAL).unwrap();
    assert!(!config.tie_word_embeddings);
    let json = MINIMAL.replacen('}', r#", "tie_word_embeddings": true}"#, 1);
    let config: Qwen3Config = serde_json::from_str(&json).unwrap();
    assert!(config.tie_word_embeddings);
  }
}
