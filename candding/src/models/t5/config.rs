use serde::Deserialize;

use crate::error::CanddingError;
use crate::error::Result;
use crate::layers::relative_attention_bias::DEFAULT_MAX_DISTANCE;
use crate::layers::relative_attention_bias::DEFAULT_NUM_BUCKETS;

#[derive(Clone, Debug, Deserialize)]
pub struct T5Config {
  pub vocab_size: usize,
  pub d_model: usize,
  pub d_kv: usize,
  pub d_ff: usize,
  pub num_layers: usize,
  pub num_heads: usize,
  /// Older T5 checkpoints declare their trained length here. Relative attention itself has no position table.
  pub n_positions: Option<usize>,
  #[serde(default = "default_buckets")]
  pub relative_attention_num_buckets: usize,
  #[serde(default = "default_distance")]
  pub relative_attention_max_distance: usize,
  #[serde(default = "default_epsilon")]
  pub layer_norm_epsilon: f64,
  #[serde(default = "default_projection")]
  pub feed_forward_proj: String,
}

fn default_buckets() -> usize {
  DEFAULT_NUM_BUCKETS
}

fn default_distance() -> usize {
  DEFAULT_MAX_DISTANCE
}

fn default_epsilon() -> f64 {
  1e-6
}

fn default_projection() -> String {
  "relu".to_owned()
}

impl T5Config {
  pub(super) fn ensure_supported(&self) -> Result<()> {
    if self.feed_forward_proj != "relu" {
      return Err(CanddingError::UnsupportedArchitecture(format!(
        "t5 with feed_forward_proj {:?}",
        self.feed_forward_proj
      )));
    }
    if [
      self.vocab_size,
      self.d_model,
      self.d_kv,
      self.d_ff,
      self.num_layers,
      self.num_heads,
    ]
    .contains(&0)
      || self.num_heads.checked_mul(self.d_kv).is_none()
      || self.n_positions == Some(0)
    {
      return Err(CanddingError::UnsupportedArchitecture(
        "t5 with invalid encoder dimensions".into(),
      ));
    }
    Ok(())
  }
}
