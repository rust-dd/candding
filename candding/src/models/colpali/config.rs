use serde::Deserialize;

use crate::CanddingError;
use crate::Result;
use crate::layers::activation::Activation;

#[derive(Deserialize)]
pub(super) struct Config {
  model_type: String,
  pub image_token_index: u32,
  pub text_config: TextConfig,
  pub vision_config: VisionConfig,
  projection_dim: Option<usize>,
}

#[derive(Deserialize)]
pub(super) struct TextConfig {
  model_type: String,
  pub vocab_size: usize,
  pub hidden_size: usize,
  pub intermediate_size: usize,
  pub num_hidden_layers: usize,
  pub num_attention_heads: usize,
  pub num_key_value_heads: usize,
  #[serde(default = "gemma_head_dim")]
  pub head_dim: usize,
  #[serde(default = "gemma_positions")]
  pub max_position_embeddings: usize,
  #[serde(default = "gemma_theta")]
  pub rope_theta: f64,
  #[serde(default = "norm_epsilon")]
  pub rms_norm_eps: f64,
  pub hidden_activation: Option<Activation>,
  #[serde(default)]
  pub attention_bias: bool,
  rope_scaling: Option<serde_json::Value>,
  num_image_tokens: Option<usize>,
}

#[derive(Deserialize)]
pub(super) struct VisionConfig {
  model_type: String,
  pub image_size: usize,
  pub patch_size: usize,
  pub hidden_size: usize,
  pub intermediate_size: usize,
  pub num_hidden_layers: usize,
  pub num_attention_heads: usize,
  #[serde(default = "rgb_channels")]
  pub num_channels: usize,
  #[serde(default = "siglip_activation")]
  pub hidden_act: Activation,
  #[serde(default = "norm_epsilon")]
  pub layer_norm_eps: f64,
  num_image_tokens: Option<usize>,
  projection_dim: Option<usize>,
}

impl Config {
  pub fn parse(json: &str) -> Result<Self> {
    let config: Self = serde_json::from_str(json)?;
    let text = &config.text_config;
    let vision = &config.vision_config;
    if config.model_type != "paligemma"
      || text.model_type != "gemma"
      || vision.model_type != "siglip_vision_model"
    {
      return Err(CanddingError::UnsupportedArchitecture(format!(
        "ColPali requires PaliGemma with Gemma and SigLIP towers, received {}/{}/{}",
        config.model_type, text.model_type, vision.model_type
      )));
    }
    if text.hidden_size == 0
      || text.intermediate_size == 0
      || text.vocab_size == 0
      || text.num_hidden_layers == 0
      || text.num_attention_heads == 0
      || text.num_key_value_heads == 0
      || !text
        .num_attention_heads
        .is_multiple_of(text.num_key_value_heads)
      || text.head_dim == 0
      || !text.head_dim.is_multiple_of(2)
      || text
        .num_attention_heads
        .checked_mul(text.head_dim)
        .is_none()
      || !(1..u32::MAX as usize).contains(&text.max_position_embeddings)
      || !text.rope_theta.is_finite()
      || text.rope_theta <= 0.0
      || text.rope_scaling.is_some()
    {
      return Err(CanddingError::UnsupportedArchitecture(
        "invalid ColPali Gemma dimensions or rotary configuration".into(),
      ));
    }
    if vision.image_size == 0
      || vision.patch_size == 0
      || !vision.image_size.is_multiple_of(vision.patch_size)
      || vision.num_channels != 3
      || vision.num_hidden_layers == 0
    {
      return Err(CanddingError::UnsupportedArchitecture(
        "invalid ColPali SigLIP image, patch or layer dimensions".into(),
      ));
    }
    let side = vision.image_size / vision.patch_size;
    let patches = side.checked_mul(side).ok_or_else(|| {
      CanddingError::UnsupportedArchitecture("ColPali patch count exceeds address space".into())
    })?;
    if [text.num_image_tokens, vision.num_image_tokens]
      .into_iter()
      .flatten()
      .any(|count| count != patches)
      || [config.projection_dim, vision.projection_dim]
        .into_iter()
        .flatten()
        .any(|width| width != text.hidden_size)
    {
      return Err(CanddingError::UnsupportedArchitecture(
        "ColPali vision token count or projection width disagrees with its language model".into(),
      ));
    }
    Ok(config)
  }
}

fn gemma_head_dim() -> usize {
  256
}

fn gemma_positions() -> usize {
  8192
}

fn gemma_theta() -> f64 {
  10_000.0
}

fn norm_epsilon() -> f64 {
  1e-6
}

fn rgb_channels() -> usize {
  3
}

fn siglip_activation() -> Activation {
  Activation::GeluPytorchTanh
}
