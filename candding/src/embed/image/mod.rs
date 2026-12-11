//! Embeddings for images in the same space as the checkpoint's text embeddings.

mod builder;
mod decode;
mod preprocess;
mod source;

pub use builder::ImageEmbeddingBuilder;
use candle_core::DType;
use candle_core::Device;
use candle_core::Tensor;
use preprocess::ImageProcessor;
pub use source::ImageSource;

use super::METAL_FORWARD_LOCK;
use super::postprocess;
use crate::Result;
use crate::models::clip::ClipVisionModel;

/// The vision tower of a CLIP checkpoint. Returned rows preserve input order.
pub struct ImageEmbedding {
  model: ClipVisionModel,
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
    let size = self.processor.crop_size();
    for batch in images.chunks(batch_size.unwrap_or(self.batch_size).max(1)) {
      let mut pixels = Vec::new();
      for input in batch {
        let values = match input.into() {
          ImageSource::Decoded(image) => self.processor.pixels(image)?,
          ImageSource::Path(path) => self.processor.pixels(&decode::open(path)?)?,
        };
        pixels.extend(values);
      }
      let _guard = self.device.is_metal().then(|| {
        METAL_FORWARD_LOCK
          .lock()
          .unwrap_or_else(|poisoned| poisoned.into_inner())
      });
      let pixels = Tensor::from_vec(pixels, (batch.len(), 3, size, size), &self.device)?
        .to_dtype(self.dtype)?;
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
