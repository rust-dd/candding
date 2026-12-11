//! Embeddings for images in the same space as the checkpoint's text embeddings.

mod builder;
mod decode;
mod preprocess;
mod source;
mod tower;

pub use builder::ImageEmbeddingBuilder;
use candle_core::DType;
use candle_core::Device;
pub(crate) use preprocess::ImageProcessor;
pub use source::ImageSource;
use tower::VisionTower;

use super::METAL_FORWARD_LOCK;
use super::postprocess;
use crate::Result;

/// The vision tower of a CLIP checkpoint. Returned rows preserve input order.
pub struct ImageEmbedding {
  model: VisionTower,
  processor: ImageProcessor,
  device: Device,
  dtype: DType,
  batch_size: usize,
  normalize: bool,
}

impl ImageEmbedding {
  pub fn builder(spec: impl Into<String>) -> ImageEmbeddingBuilder {
    ImageEmbeddingBuilder::new(spec.into())
  }

  pub fn dim(&self) -> usize {
    self.model.dim()
  }

  pub fn device(&self) -> &Device {
    &self.device
  }

  pub fn dtype(&self) -> DType {
    self.dtype
  }

  pub fn weights_dtype(&self) -> DType {
    self.model.weights_dtype()
  }

  /// Embeds PNG/JPEG paths, decoded images, or a mixture of both via `ImageSource`.
  pub fn embed<'a, S>(&self, images: &'a [S], batch_size: Option<usize>) -> Result<Vec<Vec<f32>>>
  where
    &'a S: Into<ImageSource<'a>>,
  {
    let mut rows = Vec::with_capacity(images.len());
    for batch in images.chunks(batch_size.unwrap_or(self.batch_size).max(1)) {
      let _guard = self.device.is_metal().then(|| {
        METAL_FORWARD_LOCK
          .lock()
          .unwrap_or_else(|poisoned| poisoned.into_inner())
      });
      let pixels = self.processor.batch(batch, &self.device, self.dtype)?;
      let features = self.model.forward(&pixels)?.to_dtype(DType::F32)?;
      let features = if self.normalize {
        postprocess::normalize(&features)?
      } else {
        features
      };
      rows.extend(postprocess::to_rows(&features)?);
    }
    Ok(rows)
  }
}
