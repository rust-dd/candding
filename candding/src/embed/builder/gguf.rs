use std::path::Path;
use std::path::PathBuf;

use candle_core::DType;
use candle_core::Device;

use super::TextEmbedding;
use super::TextEmbeddingBuilder;
use crate::embed::fit;
use crate::error::CanddingError;
use crate::error::Result;
use crate::hub::QWEN3_Q8_FILE;
use crate::loader;
use crate::models::qwen3::gguf;
use crate::registry::ModelDescriptor;
use crate::registry::QWEN3_GGUF;
use crate::registry::WeightsFormat;

pub(super) fn checkpoint(path: &Path, format: WeightsFormat) -> Result<Option<PathBuf>> {
  if path.is_file() {
    return Ok(Some(path.to_owned()));
  }
  if format == WeightsFormat::Gguf {
    return Ok(Some(loader::required(path, QWEN3_Q8_FILE)?));
  }
  let q8 = path.join(QWEN3_Q8_FILE);
  if q8.is_file()
    && matches!(
      loader::weight_files(path),
      Err(CanddingError::MissingWeights(_))
    )
  {
    return Ok(Some(q8));
  }
  Ok(None)
}

impl TextEmbeddingBuilder {
  pub(super) fn build_gguf(
    &self,
    path: &Path,
    registered: Option<ModelDescriptor>,
    device: Device,
    dtype: DType,
  ) -> Result<TextEmbedding> {
    if dtype != DType::F32 {
      return Err(CanddingError::UnsupportedDtype {
        model: self.spec.clone(),
        dtype,
      });
    }
    let local = registered.is_none();
    let mut descriptor = registered.unwrap_or_else(|| {
      let mut descriptor = QWEN3_GGUF.descriptor();
      descriptor.id.clone_from(&self.spec);
      descriptor
    });
    if !descriptor.dense_dirs.is_empty() {
      return Err(CanddingError::DenseMismatch {
        expected: descriptor.dense_dirs,
        found: vec![],
      });
    }
    fit::check(&self.spec, &device, path.metadata()?.len())?;
    tracing::info!(model = %self.spec, device = crate::device::describe(&device), weights = "Q8_0", "loading");
    let max_length = self.max_length.unwrap_or(descriptor.default_max_length);
    let (encoder, tokenizer) = gguf::load(path, max_length, &device)?;
    if local {
      descriptor.dim = encoder.hidden_size();
      descriptor.default_max_length = descriptor
        .default_max_length
        .min(encoder.max_position_embeddings());
    }
    if let Some(normalize) = self.normalize {
      descriptor.normalize = normalize;
    }
    Ok(TextEmbedding::new(
      encoder,
      tokenizer,
      vec![],
      descriptor,
      device,
      dtype,
      self.batch_size,
    ))
  }
}
