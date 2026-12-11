//! ColPali embeddings for document page images and their text queries.

mod builder;
mod precision;
mod tokens;

pub use builder::MultiVectorImageEmbeddingBuilder;
use candle_core::DType;
use candle_core::Device;
use candle_core::Tensor;
use tokens::PageTokens;

use super::METAL_FORWARD_LOCK;
use super::image::ImageProcessor;
use crate::MultiVectorDescriptor;
use crate::MultiVectorEmbedding;
use crate::Result;
use crate::embed::ImageSource;
use crate::models::EncoderInput;
use crate::models::colpali::ColPaliModel;
use crate::tokenizer::EncodedBatch;

/// Each page and each text query produces a matrix of normalized token vectors.
pub struct MultiVectorImageEmbedding {
  model: ColPaliModel,
  processor: ImageProcessor,
  tokens: PageTokens,
  descriptor: MultiVectorDescriptor,
  device: Device,
  dtype: DType,
  batch_size: usize,
  max_length: usize,
}

impl MultiVectorImageEmbedding {
  pub fn builder(spec: impl Into<String>) -> MultiVectorImageEmbeddingBuilder {
    MultiVectorImageEmbeddingBuilder::new(spec.into())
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

  /// Activation precision. Half-precision Metal weights and F16 CPU weights use F32 arithmetic.
  pub fn compute_dtype(&self) -> DType {
    self.model.compute_dtype()
  }

  pub fn weights_dtype(&self) -> DType {
    self.model.weights_dtype()
  }

  pub fn descriptor(&self) -> &MultiVectorDescriptor {
    &self.descriptor
  }

  /// Maximum text query length, including the trained prompt and augmentation tokens.
  pub fn max_length(&self) -> usize {
    self.max_length
  }

  pub fn query_token_count<S: AsRef<str>>(&self, texts: &[S]) -> Result<Vec<usize>> {
    Ok(self.tokens.queries(texts)?.iter().map(Vec::len).collect())
  }

  pub fn query_embed<S: AsRef<str>>(
    &self,
    texts: &[S],
    batch_size: Option<usize>,
  ) -> Result<Vec<MultiVectorEmbedding>> {
    let mut rows = Vec::with_capacity(texts.len());
    for chunk in texts.chunks(batch_size.unwrap_or(self.batch_size).max(1)) {
      let ids = self.tokens.queries(chunk)?;
      let _guard = self.lock_metal();
      let batch = self.tokens.batch(&ids, &self.device)?;
      rows.extend(self.run(batch, None)?);
    }
    Ok(rows)
  }

  /// Returns an embedding per page in input order. Its rows include the image patches and prompt.
  pub fn embed<'a, S>(
    &self,
    pages: &'a [S],
    batch_size: Option<usize>,
  ) -> Result<Vec<MultiVectorEmbedding>>
  where
    &'a S: Into<ImageSource<'a>>,
  {
    let mut rows = Vec::with_capacity(pages.len());
    for chunk in pages.chunks(batch_size.unwrap_or(self.batch_size).max(1)) {
      let _guard = self.lock_metal();
      let pixels = self
        .processor
        .batch(chunk, &self.device, self.model.pixel_dtype())?;
      let batch = self.tokens.pages(chunk.len(), &self.device)?;
      rows.extend(self.run(batch, Some(&pixels))?);
    }
    Ok(rows)
  }

  fn lock_metal(&self) -> Option<std::sync::MutexGuard<'_, ()>> {
    self
      .device
      .is_metal()
      .then(|| METAL_FORWARD_LOCK.lock().unwrap_or_else(|e| e.into_inner()))
  }

  fn run(&self, batch: EncodedBatch, pixels: Option<&Tensor>) -> Result<Vec<MultiVectorEmbedding>> {
    let input = EncoderInput {
      input_ids: &batch.input_ids,
      attention_mask: &batch.attention_mask,
      token_type_ids: &batch.token_type_ids,
      lengths: &batch.lengths,
    };
    let features = match pixels {
      Some(pixels) => self.model.page(&input, pixels)?,
      None => self.model.query(&input)?,
    }
    .to_dtype(DType::F32)?;
    Ok(
      features
        .to_vec3::<f32>()?
        .into_iter()
        .zip(batch.lengths)
        .map(|(mut rows, length)| {
          rows.truncate(length);
          MultiVectorEmbedding::from_rows(self.dim(), rows)
        })
        .collect(),
    )
  }
}

#[cfg(test)]
mod tests;
