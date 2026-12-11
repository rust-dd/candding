use serde::Deserialize;

use crate::layers::activation::Activation;

#[derive(Deserialize)]
pub(super) struct ClipConfig {
  #[serde(default)]
  text_config: TextConfig,
  #[serde(default)]
  vision_config: VisionConfig,
  text_config_dict: Option<TextConfig>,
  vision_config_dict: Option<VisionConfig>,
  #[serde(default = "projection_dim")]
  pub projection_dim: usize,
}

fn projection_dim() -> usize {
  512
}

impl ClipConfig {
  // Transformers gives the older *_config_dict precedence, including that dictionary's defaults.
  pub fn text(self) -> TextConfig {
    self.text_config_dict.unwrap_or(self.text_config)
  }

  pub fn vision(self) -> VisionConfig {
    self.vision_config_dict.unwrap_or(self.vision_config)
  }
}

#[derive(Deserialize)]
#[serde(default)]
pub(super) struct LayerConfig {
  pub num_hidden_layers: usize,
  pub hidden_act: Activation,
  pub layer_norm_eps: f64,
}

impl Default for LayerConfig {
  fn default() -> Self {
    Self {
      num_hidden_layers: 12,
      hidden_act: Activation::QuickGelu,
      layer_norm_eps: 1e-5,
    }
  }
}

#[derive(Deserialize)]
#[serde(default)]
pub(super) struct TextConfig {
  #[serde(flatten)]
  pub layers: LayerConfig,
  pub hidden_size: usize,
  pub num_attention_heads: usize,
  pub intermediate_size: usize,
  pub vocab_size: usize,
  pub max_position_embeddings: usize,
  pub eos_token_id: u32,
}

impl Default for TextConfig {
  fn default() -> Self {
    Self {
      layers: LayerConfig::default(),
      hidden_size: 512,
      num_attention_heads: 8,
      intermediate_size: 2048,
      vocab_size: 49408,
      max_position_embeddings: 77,
      eos_token_id: 49407,
    }
  }
}

#[derive(Deserialize)]
#[serde(default)]
pub(super) struct VisionConfig {
  #[serde(flatten)]
  pub layers: LayerConfig,
  pub hidden_size: usize,
  pub num_attention_heads: usize,
  pub intermediate_size: usize,
  pub image_size: usize,
  pub patch_size: usize,
  pub num_channels: usize,
}

impl Default for VisionConfig {
  fn default() -> Self {
    Self {
      layers: LayerConfig::default(),
      hidden_size: 768,
      num_attention_heads: 12,
      intermediate_size: 3072,
      image_size: 224,
      patch_size: 32,
      num_channels: 3,
    }
  }
}
