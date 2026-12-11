use candle_core::DType;
use candle_core::Tensor;

use crate::Result;
use crate::models::clip::ClipVisionModel;
use crate::models::jina_clip::JinaVisionModel;

pub(super) enum VisionTower {
  Clip(ClipVisionModel),
  Jina(JinaVisionModel),
}

impl VisionTower {
  pub(super) fn forward(&self, pixels: &Tensor) -> Result<Tensor> {
    match self {
      Self::Clip(model) => model.forward(pixels),
      Self::Jina(model) => model.forward(pixels),
    }
  }

  pub(super) fn image_size(&self) -> usize {
    match self {
      Self::Clip(model) => model.image_size(),
      Self::Jina(model) => model.image_size(),
    }
  }

  pub(super) fn dim(&self) -> usize {
    match self {
      Self::Clip(model) => model.dim(),
      Self::Jina(model) => model.dim(),
    }
  }

  pub(super) fn weights_dtype(&self) -> DType {
    match self {
      Self::Clip(model) => model.weights_dtype(),
      Self::Jina(model) => model.weights_dtype(),
    }
  }
}
