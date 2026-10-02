use serde::Deserialize;

use crate::error::CanddingError;
use crate::error::Result;

/// `ModernBertConfig`'s fields as `Alibaba-NLP/gte-modernbert-base` publishes them
/// (`configuration_modernbert.py:79-111`), restricted to what this family's load and its `ensure_supported`
/// checks read. `serde` ignores every other published key: `architectures`, `attention_dropout`, `bos_token_id`,
/// `classifier_activation`, `classifier_bias`, `classifier_dropout`, `classifier_pooling`, `cls_token_id`,
/// `decoder_bias`, `deterministic_flash_attn`, `embedding_dropout`, `eos_token_id`, `gradient_checkpointing`,
/// `initializer_cutoff_factor`, `initializer_range`, `layer_norm_eps`, `mlp_dropout`, `model_type`,
/// `pad_token_id`, `position_embedding_type`, `sep_token_id`, `sparse_pred_ignore_index`, `sparse_prediction`,
/// `torch_dtype` and `transformers_version`.
#[derive(Clone, Debug, Deserialize)]
pub struct ModernBertConfig {
  pub hidden_size: usize,
  pub num_attention_heads: usize,
  pub num_hidden_layers: usize,
  pub intermediate_size: usize,
  #[serde(default = "default_hidden_activation")]
  pub hidden_activation: String,
  #[serde(default = "default_global_attn_every_n_layers")]
  pub global_attn_every_n_layers: usize,
  #[serde(default = "default_local_attention")]
  pub local_attention: usize,
  #[serde(default = "default_global_rope_theta")]
  pub global_rope_theta: f64,
  #[serde(default = "default_local_rope_theta")]
  pub local_rope_theta: f64,
  #[serde(default = "default_attention_bias")]
  pub attention_bias: bool,
  #[serde(default = "default_mlp_bias")]
  pub mlp_bias: bool,
  #[serde(default = "default_norm_bias")]
  pub norm_bias: bool,
  #[serde(default = "default_norm_eps")]
  pub norm_eps: f64,
  pub vocab_size: usize,
  pub max_position_embeddings: usize,
}

/// `ModernBertConfig.hidden_activation`'s own default, `configuration_modernbert.py:84`.
fn default_hidden_activation() -> String {
  "gelu".to_string()
}

/// Not a declared field: `__post_init__` reads it from `kwargs` with this default, the backward-compatible
/// fallback for configs that still carry the old simple-int pattern (`configuration_modernbert.py:115`).
fn default_global_attn_every_n_layers() -> usize {
  3
}

/// `ModernBertConfig.local_attention`'s own default, `configuration_modernbert.py:99`.
fn default_local_attention() -> usize {
  128
}

/// Not a declared field either: `convert_rope_params_to_dict` reads it from `kwargs`, falling back to
/// `default_theta["global"]` (`configuration_modernbert.py:77` and `:142`).
fn default_global_rope_theta() -> f64 {
  160_000.0
}

/// The sliding-attention table's base, read the same way (`configuration_modernbert.py:77` and `:147`).
fn default_local_rope_theta() -> f64 {
  10_000.0
}

/// `ModernBertConfig.attention_bias`'s own default, `configuration_modernbert.py:95`.
fn default_attention_bias() -> bool {
  false
}

/// `ModernBertConfig.mlp_bias`'s own default, `configuration_modernbert.py:101`.
fn default_mlp_bias() -> bool {
  false
}

/// `ModernBertConfig.norm_bias`'s own default, `configuration_modernbert.py:89`.
fn default_norm_bias() -> bool {
  false
}

/// `ModernBertConfig.norm_eps`'s own default, `configuration_modernbert.py:88`.
fn default_norm_eps() -> f64 {
  1e-5
}

impl ModernBertConfig {
  pub fn head_dim(&self) -> usize {
    self.hidden_size / self.num_attention_heads
  }

  /// Layer `i` is global exactly when `i % global_attn_every_n_layers == 0` — `__post_init__`'s own rule
  /// (`configuration_modernbert.py:118`), which makes layer 0 global too.
  pub fn is_global(&self, layer: usize) -> bool {
    layer.is_multiple_of(self.global_attn_every_n_layers)
  }

  /// The reference keeps key `j` for query `i` when `|i - j| <= local_attention / 2`, inclusive
  /// (`config.sliding_window`, `configuration_modernbert.py:159-162`, and `masking_utils.py`'s
  /// `sliding_window_bidirectional_overlay`). `AttentionMask::sliding` keeps a key when `|i - j| < window`,
  /// exclusive, so the window that reproduces the inclusive rule is `local_attention / 2 + 1`: 65 for the
  /// published 128. At seq 300, query 100 sees keys 36..=164, 129 of them, which `|i - j| < 65` gives and
  /// `|i - j| < 64` does not.
  pub fn attention_window(&self) -> usize {
    self.local_attention / 2 + 1
  }

  /// Six checks, in the test's order: the activation, the three bias flags, the layer-alternation modulus and
  /// the local window's parity. Each message names the field and the value, in the same form
  /// `nomic_bert/config.rs`'s own `ensure_supported` uses.
  pub fn ensure_supported(&self) -> Result<()> {
    if self.hidden_activation != "gelu" {
      return Err(CanddingError::UnsupportedArchitecture(format!(
        "modernbert: hidden_activation {} is not supported; the port applies the erf GELU",
        self.hidden_activation
      )));
    }
    if self.attention_bias {
      return Err(CanddingError::UnsupportedArchitecture(format!(
        "modernbert: attention_bias {} is not supported; no attention bias tensor is loaded",
        self.attention_bias
      )));
    }
    if self.mlp_bias {
      return Err(CanddingError::UnsupportedArchitecture(format!(
        "modernbert: mlp_bias {} is not supported; no MLP bias tensor is loaded",
        self.mlp_bias
      )));
    }
    if self.norm_bias {
      return Err(CanddingError::UnsupportedArchitecture(format!(
        "modernbert: norm_bias {} is not supported; every norm is loaded weight-only",
        self.norm_bias
      )));
    }
    if self.global_attn_every_n_layers == 0 {
      return Err(CanddingError::UnsupportedArchitecture(format!(
        "modernbert: global_attn_every_n_layers {} is not supported; a modulus of zero",
        self.global_attn_every_n_layers
      )));
    }
    if !self.local_attention.is_multiple_of(2) {
      return Err(CanddingError::UnsupportedArchitecture(format!(
        "modernbert: local_attention {} is not supported; the reference halves it with integer division; the \
         port would round",
        self.local_attention
      )));
    }
    Ok(())
  }
}

#[cfg(test)]
mod tests;
