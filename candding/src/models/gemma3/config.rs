use serde::Deserialize;

use crate::layers::activation::Activation;

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LayerType {
  SlidingAttention,
  FullAttention,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Gemma3Config {
  pub vocab_size: usize,
  pub hidden_size: usize,
  pub num_hidden_layers: usize,
  pub num_attention_heads: usize,
  pub num_key_value_heads: usize,
  pub head_dim: usize,
  pub intermediate_size: usize,
  #[serde(default = "default_act")]
  pub hidden_activation: Activation,
  pub max_position_embeddings: usize,
  #[serde(default = "default_eps")]
  pub rms_norm_eps: f64,
  #[serde(default = "default_global_theta")]
  pub rope_theta: f64,
  #[serde(default = "default_local_theta")]
  pub rope_local_base_freq: f64,
  #[serde(default = "default_window")]
  pub sliding_window: usize,
  #[serde(default)]
  pub layer_types: Option<Vec<LayerType>>,
  #[serde(default, rename = "_sliding_window_pattern")]
  pub sliding_window_pattern: Option<usize>,
  pub query_pre_attn_scalar: f64,
  #[serde(default)]
  pub use_bidirectional_attention: bool,
  #[serde(default)]
  pub attention_bias: bool,
  #[serde(default)]
  pub attn_logit_softcapping: Option<f64>,
}

fn default_act() -> Activation {
  Activation::GeluPytorchTanh
}

fn default_eps() -> f64 {
  1e-6
}

fn default_global_theta() -> f64 {
  1_000_000.0
}

fn default_local_theta() -> f64 {
  10_000.0
}

fn default_window() -> usize {
  512
}

impl Gemma3Config {
  /// `layer_types` from the config, else every `pattern`-th layer (default 6) is global, the rest sliding.
  pub fn layer_types(&self) -> Vec<LayerType> {
    if let Some(types) = &self.layer_types {
      return types.clone();
    }
    let pattern = self.sliding_window_pattern.unwrap_or(6).max(1);
    (0..self.num_hidden_layers)
      .map(|i| {
        if (i + 1) % pattern == 0 {
          LayerType::FullAttention
        } else {
          LayerType::SlidingAttention
        }
      })
      .collect()
  }
}
