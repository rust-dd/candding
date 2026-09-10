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
