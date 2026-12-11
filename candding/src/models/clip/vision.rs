use candle_core::DType;
use candle_core::Module;
use candle_core::Tensor;
use candle_nn::Conv2d;
use candle_nn::Conv2dConfig;
use candle_nn::Linear;
use candle_nn::VarBuilder;
use candle_nn::conv2d_no_bias;
use candle_nn::linear_no_bias;

use super::config::ClipConfig;
use super::layer::ClipTransformer;
use crate::CanddingError;
use crate::Result;
use crate::layers::layer_norm::LayerNorm;
use crate::layers::mask::AttentionMask;

pub struct ClipVisionModel {
  patches: Conv2d,
  class: Tensor,
  positions: Tensor,
  pre_norm: LayerNorm,
  encoder: ClipTransformer,
  post_norm: LayerNorm,
  projection: Linear,
  image_size: usize,
}

impl ClipVisionModel {
  pub fn load(config_json: &str, vb: VarBuilder) -> Result<Self> {
    let config: ClipConfig = serde_json::from_str(config_json)?;
    let projection_dim = config.projection_dim;
    let config = config.vision();
    let tower = vb.pp("vision_model");
    let embeddings = tower.pp("embeddings");
    let hidden = config.hidden_size;
    let num_positions = config
      .image_size
      .checked_div(config.patch_size)
      .filter(|&side| side > 0)
      .and_then(|side| side.checked_mul(side))
      .and_then(|patches| patches.checked_add(1))
      .ok_or_else(|| {
        CanddingError::UnsupportedArchitecture(format!(
          "CLIP patch_size={} for image_size={}",
          config.patch_size, config.image_size
        ))
      })?;
    let encoder = ClipTransformer::load(
      &config.layers,
      hidden,
      config.num_attention_heads,
      config.intermediate_size,
      tower.clone(),
    )?;
    Ok(Self {
      patches: conv2d_no_bias(
        config.num_channels,
        hidden,
        config.patch_size,
        Conv2dConfig {
          stride: config.patch_size,
          ..Default::default()
        },
        embeddings.pp("patch_embedding"),
      )?,
      class: embeddings.get(hidden, "class_embedding")?,
      positions: embeddings.get((num_positions, hidden), "position_embedding.weight")?,
      pre_norm: LayerNorm::load(
        tower.pp("pre_layrnorm"),
        hidden,
        config.layers.layer_norm_eps,
      )?,
      post_norm: LayerNorm::load(
        tower.pp("post_layernorm"),
        hidden,
        config.layers.layer_norm_eps,
      )?,
      projection: linear_no_bias(hidden, projection_dim, vb.pp("visual_projection"))?,
      encoder,
      image_size: config.image_size,
    })
  }

  /// Projects the image's final class token. Pixels have shape (batch, channels, height, width).
  pub fn forward(&self, pixels: &Tensor) -> Result<Tensor> {
    let (batch, _, height, width) = pixels.dims4()?;
    if (height, width) != (self.image_size, self.image_size) {
      return Err(
        candle_core::Error::Msg(format!(
          "CLIP expects {} by {} pixels, received {height} by {width}",
          self.image_size, self.image_size
        ))
        .into(),
      );
    }
    let patches = self
      .patches
      .forward(&pixels.to_dtype(self.weights_dtype())?)?
      .flatten_from(2)?
      .transpose(1, 2)?;
    let class = self.class.broadcast_as((batch, 1, self.class.dim(0)?))?;
    let hidden = Tensor::cat(&[&class, &patches], 1)?.broadcast_add(&self.positions)?;
    let hidden = self
      .encoder
      .forward(self.pre_norm.forward(&hidden)?, &AttentionMask::none())?;
    let class = self
      .post_norm
      .forward(&hidden.narrow(1, 0, 1)?.squeeze(1)?)?;
    Ok(self.projection.forward(&class)?)
  }

  pub fn dim(&self) -> usize {
    self.projection.weight().dims()[0]
  }

  pub fn image_size(&self) -> usize {
    self.image_size
  }

  pub fn weights_dtype(&self) -> DType {
    self.patches.weight().dtype()
  }
}
