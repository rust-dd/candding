use serde::Deserialize;

use crate::error::CanddingError;
use crate::error::Result;

/// `GteNewConfig`'s fields as `Alibaba-NLP/gte-multilingual-base` and `Alibaba-NLP/gte-base-en-v1.5` publish them
/// (`NewConfig.__init__`, `configuration.py:94-119`), restricted to what this family's forward and its
/// `ensure_supported` checks read. `serde` ignores every other published key: `architectures`, `model_type`,
/// `hidden_dropout_prob`, `attention_probs_dropout_prob`, `pad_token_id`, `torch_dtype`, `initializer_range`,
/// `transformers_version`, `classifier_dropout`, `num_labels` and `auto_map`.
#[derive(Clone, Debug, Deserialize)]
pub struct GteNewConfig {
  pub hidden_size: usize,
  pub num_hidden_layers: usize,
  pub num_attention_heads: usize,
  pub intermediate_size: usize,
  pub vocab_size: usize,
  /// No default. `0` (en-v1.5) and `1` (mGTE) are both real, checkpoint-declared values: `0` means no
  /// token-type table exists at all, not a table of size zero. `NewConfig.__init__`'s own default is `1`
  /// (`configuration.py:105`), but defaulting this field risks silently building a token-type table a
  /// checkpoint that omits the key does not carry, so — like `vocab_size` and `hidden_size` — it is required.
  pub type_vocab_size: usize,
  #[serde(default = "default_hidden_act")]
  pub hidden_act: String,
  #[serde(default = "default_layer_norm_type")]
  pub layer_norm_type: String,
  #[serde(default = "default_layer_norm_eps")]
  pub layer_norm_eps: f64,
  #[serde(default = "default_position_embedding_type")]
  pub position_embedding_type: String,
  #[serde(default = "default_rope_theta")]
  pub rope_theta: f64,
  /// Present in both published `config.json` files, but `NewConfig.__init__`'s own default is `None`
  /// (`configuration.py:112`); the absent case is a plain, unscaled rotary table.
  #[serde(default)]
  pub rope_scaling: Option<RopeScaling>,
  pub max_position_embeddings: usize,
  #[serde(default = "default_pack_qkv")]
  pub pack_qkv: bool,
  #[serde(default = "default_unpad_inputs")]
  pub unpad_inputs: bool,
  #[serde(default = "default_use_memory_efficient_attention")]
  pub use_memory_efficient_attention: bool,
}

/// The nested `rope_scaling` object both checkpoints publish, `{"factor": <f64>, "type": "ntk"}`
/// (`NewConfig.__init__`'s own doc, `configuration.py:66-73`; read in `_init_rope`, `modeling.py:318-325`).
/// `type` is a Rust keyword, so the field is the raw identifier `r#type`; serde matches a raw-identifier field
/// against the JSON key with the `r#` stripped, so no `#[serde(rename = "type")]` is needed.
#[derive(Clone, Debug, Deserialize)]
pub struct RopeScaling {
  pub factor: f64,
  pub r#type: String,
}

/// `NewConfig.__init__`'s own default, `configuration.py:101`.
fn default_hidden_act() -> String {
  "gelu".to_string()
}

/// `NewConfig.__init__`'s own default, `configuration.py:107`.
fn default_layer_norm_type() -> String {
  "layer_norm".to_string()
}

/// `NewConfig.__init__`'s own default, `configuration.py:108`.
fn default_layer_norm_eps() -> f64 {
  1e-12
}

/// `NewConfig.__init__`'s own default, `configuration.py:110`.
fn default_position_embedding_type() -> String {
  "rope".to_string()
}

/// `NewConfig.__init__`'s own default, `configuration.py:111`.
fn default_rope_theta() -> f64 {
  10_000.0
}

/// `NewConfig.__init__`'s own default, `configuration.py:114`.
fn default_pack_qkv() -> bool {
  true
}

/// `NewConfig.__init__`'s own default, `configuration.py:115`.
fn default_unpad_inputs() -> bool {
  false
}

/// `NewConfig.__init__`'s own default, `configuration.py:116`.
fn default_use_memory_efficient_attention() -> bool {
  false
}

impl GteNewConfig {
  pub fn head_dim(&self) -> usize {
    self.hidden_size / self.num_attention_heads
  }

  /// The reference rescales at construction, not past a trained length: `inv_freq[i] = (theta * factor)^(-2i/dim)`
  /// times the uniform constant `factor^(-2/dim)`. These are the two checkpoints' own numbers
  /// (`NTKScalingRotaryEmbedding.__init__`, `modeling.py:222-227`; the rescale itself in `_set_cos_sin_cache`,
  /// `modeling.py:233` for `theta * factor`, `:237` for the constant). This method returns `theta * factor`, or
  /// the declared `rope_theta` unscaled when `rope_scaling` is absent.
  pub fn rope_theta_effective(&self) -> f64 {
    match &self.rope_scaling {
      Some(scaling) => self.rope_theta * scaling.factor,
      None => self.rope_theta,
    }
  }

  /// The reference rescales at construction, not past a trained length: `inv_freq[i] = (theta * factor)^(-2i/dim)`
  /// times the uniform constant `factor^(-2/dim)`. These are the two checkpoints' own numbers
  /// (`NTKScalingRotaryEmbedding.__init__`, `modeling.py:222-227`; the constant itself in `_set_cos_sin_cache`,
  /// `modeling.py:237`). This method returns the constant, or `1.0` unscaled when `rope_scaling` is absent.
  pub fn rope_frequency_scale(&self) -> f64 {
    match &self.rope_scaling {
      Some(scaling) => scaling.factor.powf(-2.0 / self.head_dim() as f64),
      None => 1.0,
    }
  }

  /// `type_vocab_size` 0 means no table exists, not a table of size zero; 1 means a real one-row table.
  /// `NewEmbeddings.__init__` only builds `token_type_embeddings` `if self.type_vocab_size > 0`
  /// (`modeling.py:300-301`).
  pub fn has_token_types(&self) -> bool {
    self.type_vocab_size > 0
  }

  /// Eight checks, in the test's order. Each message names the field and the value, in the same form
  /// `modernbert/config.rs`'s own `ensure_supported` uses.
  pub fn ensure_supported(&self) -> Result<()> {
    if self.hidden_act != "gelu" {
      return Err(CanddingError::UnsupportedArchitecture(format!(
        "gte_new: hidden_act {} is not supported; the port applies the erf GELU",
        self.hidden_act
      )));
    }
    if self.layer_norm_type != "layer_norm" {
      return Err(CanddingError::UnsupportedArchitecture(format!(
        "gte_new: layer_norm_type {} is not supported; the port always loads LayerNorm with a bias, not RMSNorm",
        self.layer_norm_type
      )));
    }
    if self.position_embedding_type != "rope" {
      return Err(CanddingError::UnsupportedArchitecture(format!(
        "gte_new: position_embedding_type {} is not supported; the reference's absolute branch builds a \
         position table this port has none of",
        self.position_embedding_type
      )));
    }
    if !self.pack_qkv {
      return Err(CanddingError::UnsupportedArchitecture(format!(
        "gte_new: pack_qkv {} is not supported; the port reads one fused projection",
        self.pack_qkv
      )));
    }
    if self.unpad_inputs {
      return Err(CanddingError::UnsupportedArchitecture(format!(
        "gte_new: unpad_inputs {} is not supported; the unpad/pad_input path is not transcribed",
        self.unpad_inputs
      )));
    }
    if self.use_memory_efficient_attention {
      return Err(CanddingError::UnsupportedArchitecture(format!(
        "gte_new: use_memory_efficient_attention {} is not supported; the xformers path is not transcribed",
        self.use_memory_efficient_attention
      )));
    }
    if let Some(scaling) = &self.rope_scaling {
      if scaling.r#type != "ntk" {
        return Err(CanddingError::UnsupportedArchitecture(format!(
          "gte_new: rope_scaling.type {} is not supported; only \"ntk\" is implemented, the reference's linear \
           and dynamic branches are commented out",
          scaling.r#type
        )));
      }
    }
    if self.type_vocab_size > 1 {
      return Err(CanddingError::UnsupportedArchitecture(format!(
        "gte_new: type_vocab_size {} is not supported; the reference zeroes ids below 2, so a real second \
         segment would change the forward",
        self.type_vocab_size
      )));
    }
    Ok(())
  }
}

#[cfg(test)]
mod tests;
