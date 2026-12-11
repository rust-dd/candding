use candle_core::DType;
use candle_core::Module;
use candle_core::Tensor;
use candle_nn::Conv2d;
use candle_nn::Conv2dConfig;
use candle_nn::VarBuilder;
use candle_nn::conv2d;

use super::config::Config;
use super::layer::NORM_EPS;
use super::layer::VisionLayer;
use super::rotary::VisionRotary;
use crate::CanddingError;
use crate::Result;
use crate::layers::layer_norm::LayerNorm;

pub struct JinaVisionModel {
  patches: Conv2d,
  class: Tensor,
  positions: Tensor,
  rope: VisionRotary,
  layers: Vec<VisionLayer>,
  norm: LayerNorm,
  image_size: usize,
}

impl JinaVisionModel {
  pub fn load(config_json: &str, vb: VarBuilder) -> Result<Self> {
    let config = Config::parse(config_json)?;
    let c = config.vision_config;
    let positions = c.num_positions(config.projection_dim)?;
    let vb = vb.pp("vision_model");
    let layers = (0..c.layers)
      .map(|i| VisionLayer::load(&c, vb.pp(format!("blocks.{i}"))))
      .collect::<Result<Vec<_>>>()?;
    Ok(Self {
      patches: conv2d(
        3,
        c.width,
        c.patch_size,
        Conv2dConfig {
          stride: c.patch_size,
          ..Default::default()
        },
        vb.pp("patch_embed.proj"),
      )?,
      class: vb.get((1, 1, c.width), "cls_token")?,
      positions: vb.get((1, positions, c.width), "pos_embed")?,
      rope: VisionRotary::new(
        c.image_size / c.patch_size,
        c.pt_hw_seq_len,
        c.head_width,
        vb.dtype(),
        vb.device(),
      )?,
      layers,
      norm: LayerNorm::load(vb.pp("norm"), c.width, NORM_EPS)?,
      image_size: c.image_size,
    })
  }

  pub fn forward(&self, pixels: &Tensor) -> Result<Tensor> {
    let (batch, channels, height, width) = pixels.dims4()?;
    if (channels, height, width) != (3, self.image_size, self.image_size) {
      return Err(CanddingError::Image(format!(
        "Jina CLIP expects 3 × {} × {} pixels, received {channels} × {height} × {width}",
        self.image_size, self.image_size
      )));
    }
    let patches = self
      .patches
      .forward(&pixels.to_dtype(self.weights_dtype())?)?
      .flatten_from(2)?
      .transpose(1, 2)?;
    let class = self.class.broadcast_as((batch, 1, self.dim()))?;
    let mut xs = Tensor::cat(&[class, patches], 1)?.broadcast_add(&self.positions)?;
    for layer in &self.layers {
      xs = layer.forward(&xs, &self.rope)?;
    }
    Ok(self.norm.forward(&xs.narrow(1, 0, 1)?.squeeze(1)?)?)
  }

  pub fn dim(&self) -> usize {
    self.class.dims()[2]
  }

  pub fn image_size(&self) -> usize {
    self.image_size
  }

  pub fn weights_dtype(&self) -> DType {
    self.patches.weight().dtype()
  }
}
