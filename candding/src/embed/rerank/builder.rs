//! `TextCrossEncoderBuilder`, split out of `rerank.rs` the same way `MultiVectorTextEmbeddingBuilder` is split
//! out of `multi_vector.rs`.

use std::fs;

use candle_core::DType;
use candle_core::Device;

use super::TextCrossEncoder;
use crate::device;
use crate::embed::builder::resolve_dtype;
use crate::error::CanddingError;
use crate::error::Result;
use crate::hub;
use crate::hub::ModelSource;
use crate::loader;
use crate::models;
use crate::registry;
use crate::registry::DtypeSupport;
use crate::registry::Support;
use crate::registry::rerank::RerankDescriptor;
use crate::tokenizer::TextTokenizer;
use crate::tokenizer::read_pad_token;
use crate::weights;

/// Matches every other pipeline's own default: `MultiVectorTextEmbeddingBuilder`'s own doc explains why eight is
/// kept rather than invented fresh for this pipeline too — a reranker's per-pair cost is one forward pass over a
/// short sequence, not a vocabulary-sized intermediate, so there is no memory-cliff reasoning specific to this
/// head shape either.
const DEFAULT_BATCH_SIZE: usize = 8;

pub struct TextCrossEncoderBuilder {
  spec: String,
  revision: String,
  device: Option<Device>,
  dtype: Option<DType>,
  max_length: Option<usize>,
  batch_size: usize,
  descriptor: Option<RerankDescriptor>,
}

impl TextCrossEncoderBuilder {
  pub(crate) fn new(spec: impl Into<String>) -> Self {
    Self {
      spec: spec.into(),
      revision: "main".to_string(),
      device: None,
      dtype: None,
      max_length: None,
      batch_size: DEFAULT_BATCH_SIZE,
      descriptor: None,
    }
  }

  pub fn device(mut self, device: Device) -> Self {
    self.device = Some(device);
    self
  }

  pub fn dtype(mut self, dtype: DType) -> Self {
    self.dtype = Some(dtype);
    self
  }

  /// Capped at the model's own `max_position_embeddings` when building.
  pub fn max_length(mut self, max_length: usize) -> Self {
    self.max_length = Some(max_length);
    self
  }

  pub fn batch_size(mut self, batch_size: usize) -> Self {
    self.batch_size = batch_size.max(1);
    self
  }

  pub fn revision(mut self, revision: impl Into<String>) -> Self {
    self.revision = revision.into();
    self
  }

  /// Supplies or overrides the descriptor, for a rerank head outside the registry.
  pub fn descriptor(mut self, descriptor: RerankDescriptor) -> Self {
    self.descriptor = Some(descriptor);
    self
  }

  pub fn build(self) -> Result<TextCrossEncoder> {
    let overridden = self.descriptor.is_some();
    let descriptor = match self.descriptor {
      Some(descriptor) => descriptor,
      None => registry::rerank::lookup(&self.spec)
        .ok_or_else(|| CanddingError::UnregisteredRerankModel(self.spec.clone()))?,
    };
    let spec = if overridden {
      self.spec.as_str()
    } else {
      descriptor.id.as_str()
    };
    let source = ModelSource::parse(spec, &self.revision);
    let dir = hub::resolve(&source, descriptor.weights)?;
    let files = loader::discover(&dir, loader::Pipeline::Dense)?;
    let config_json = fs::read_to_string(&files.config)?;
    let architecture = loader::read_architecture(&files.config)?;
    let device = match self.device {
      Some(device) => device,
      None => device::auto()?,
    };
    let dtype = resolve_dtype(&self.spec, self.dtype, DType::F32, &device)?;
    reject_unsupported_rerank_dtype(&self.spec, dtype, descriptor.dtypes, &device)?;
    tracing::info!(model = %self.spec, device = device::describe(&device), dtype = dtype.as_str(), "loading rerank model");
    let vb = unsafe { weights::var_builder(&files.weights, dtype, &device)? };
    let model = models::load_rerank(
      descriptor.head,
      &architecture,
      &config_json,
      vb,
      descriptor.score_activation,
      descriptor.alibi_variant,
    )?;
    let max_length = self
      .max_length
      .unwrap_or(descriptor.default_max_length)
      .min(model.max_position_embeddings());
    let pad = read_pad_token(&config_json, files.tokenizer_config.as_deref())?;
    let tokenizer = TextTokenizer::from_file(&files.tokenizer, max_length, pad)?;
    Ok(TextCrossEncoder::new(
      model,
      tokenizer,
      descriptor,
      device,
      dtype,
      self.batch_size,
    ))
  }
}

/// The rerank counterpart of `embed::multi_vector::build::reject_unsupported_multi_vector_dtype` and
/// `embed::sparse::build::reject_unsupported_sparse_dtype`: a catalog entry marks a dtype `Unsupported` when its
/// own numbers do not survive it on any device, and `dtype_needs_accelerator` is the one combination neither
/// `DtypeSupport` nor `Support` can say on its own — a dtype this checkpoint computes correctly on an accelerator
/// and not on the CPU.
fn reject_unsupported_rerank_dtype(
  model: &str,
  dtype: DType,
  dtypes: DtypeSupport,
  device: &Device,
) -> Result<()> {
  if dtypes.status(dtype) == Support::Unsupported {
    return Err(CanddingError::UnsupportedDtype {
      model: model.to_string(),
      dtype: dtype.as_str().to_string(),
    });
  }
  if device.is_cpu() && registry::rerank::dtype_needs_accelerator(model, dtype) {
    return Err(CanddingError::UnsupportedOnDevice {
      model: model.to_string(),
      device: "cpu".to_string(),
      op: format!(
        "{} matmul for this checkpoint (it is accelerator-only there)",
        dtype.as_str()
      ),
    });
  }
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn default_batch_size_is_eight() {
    let builder = TextCrossEncoderBuilder::new("org/unregistered");
    assert_eq!(builder.batch_size, 8);
  }
}
