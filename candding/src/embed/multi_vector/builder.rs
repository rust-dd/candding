//! `MultiVectorTextEmbeddingBuilder`, split out of `multi_vector.rs` once adding a second, query-side tokenizer
//! pushed that file over the house 300-line cap — the same move `embed::builder`/`embed::text` already made for
//! the dense pipeline's own builder and embedder.

use std::fs;

use candle_core::DType;
use candle_core::Device;

use super::MultiVectorTextEmbedding;
use super::build;
use crate::device;
use crate::embed::builder::resolve_dtype;
use crate::error::CanddingError;
use crate::error::Result;
use crate::hub;
use crate::hub::ModelSource;
use crate::loader;
use crate::models;
use crate::registry;
use crate::registry::multi_vector::MultiVectorDescriptor;
use crate::tokenizer::TextTokenizer;
use crate::tokenizer::read_pad_token;
use crate::weights;

/// `SparseTextEmbedding`'s own `DEFAULT_BATCH_SIZE` reasoning does not transfer: a multi-vector head's per-row
/// cost is `dim` floats, not a vocabulary-sized intermediate, so there is no equivalent memory cliff this default
/// is chosen against. Eight is kept anyway, matching both other embedding pipelines in this crate, rather than
/// invented fresh with no measurement behind it.
const DEFAULT_BATCH_SIZE: usize = 8;

pub struct MultiVectorTextEmbeddingBuilder {
  spec: String,
  revision: String,
  device: Option<Device>,
  dtype: Option<DType>,
  max_length: Option<usize>,
  batch_size: usize,
  descriptor: Option<MultiVectorDescriptor>,
}

impl MultiVectorTextEmbeddingBuilder {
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

  /// Capped at the model's `max_position_embeddings` when building. Sets the document-side tokenizer's own
  /// length; a checkpoint whose `MultiVectorDescriptor::query_length` names a fixed query width keeps that width
  /// regardless of this setting, since query padding is the model's own contract rather than an ordinary
  /// truncation convenience a caller can override (see `build::build_query_tokenizer`'s own doc).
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

  /// Supplies or overrides the descriptor, for a multi-vector head outside the registry.
  pub fn descriptor(mut self, descriptor: MultiVectorDescriptor) -> Self {
    self.descriptor = Some(descriptor);
    self
  }

  pub fn build(self) -> Result<MultiVectorTextEmbedding> {
    let overridden = self.descriptor.is_some();
    let descriptor = match self.descriptor {
      Some(descriptor) => descriptor,
      None => registry::multi_vector::lookup(&self.spec)
        .ok_or_else(|| CanddingError::UnregisteredMultiVectorModel(self.spec.clone()))?,
    };
    let spec = if overridden {
      self.spec.as_str()
    } else {
      descriptor.id.as_str()
    };
    build::require_fixed_query_length(spec, &descriptor)?;
    let source = ModelSource::parse(spec, &self.revision);
    let dir = hub::resolve(&source, descriptor.weights)?;
    let files = loader::discover(&dir, loader::Pipeline::Dense)?;
    let config_json = fs::read_to_string(&files.config)?;
    let device = match self.device {
      Some(device) => device,
      None => device::auto()?,
    };
    let dtype = resolve_dtype(&self.spec, self.dtype, DType::F32, &device)?;
    build::reject_unsupported_multi_vector_dtype(&self.spec, dtype, descriptor.dtypes, &device)?;
    tracing::info!(model = %self.spec, device = device::describe(&device), dtype = dtype.as_str(), "loading multi-vector model");
    let vb = unsafe { weights::var_builder(&files.weights, dtype, &device)? };
    let model = models::load_multi_vector(
      descriptor.head,
      &config_json,
      vb,
      files.colbert_linear.as_deref(),
      &files.tokenizer,
      models::MultiVectorConventions {
        keeps_cls_row: descriptor.keeps_cls_row,
        projection_in: descriptor.projection_in,
        projection_out: descriptor.projection_out,
        projection_bias: descriptor.projection_bias,
        normalize: descriptor.normalize,
        attends_to_mask_tokens: descriptor.attends_to_mask_tokens,
      },
    )?;
    let max_length = self
      .max_length
      .unwrap_or(descriptor.default_max_length)
      .min(model.max_position_embeddings());
    let pad = read_pad_token(&config_json, files.tokenizer_config.as_deref())?;
    let mut tokenizer = TextTokenizer::from_file(&files.tokenizer, max_length, pad.clone())?;
    build::register_marker(&mut tokenizer, descriptor.document_marker.as_deref())?;
    let query_tokenizer = build::build_query_tokenizer(
      &files.tokenizer,
      max_length,
      pad,
      &descriptor,
      model.max_position_embeddings(),
      files.tokenizer_config.as_deref(),
    )?;
    Ok(MultiVectorTextEmbedding::new(
      model,
      tokenizer,
      query_tokenizer,
      descriptor,
      device,
      dtype,
      self.batch_size,
    ))
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  /// Reads the private field directly: this builder's own `batch_size` has no public getter (only the
  /// consuming setter every builder field shares), and `default_batch_size_is_eight`'s own doc in `embed::
  /// multi_vector::tests` used to check this too, before `MultiVectorTextEmbeddingBuilder` moved into its own
  /// module and stopped being a private-field sibling of that test.
  #[test]
  fn default_batch_size_is_eight() {
    let builder = MultiVectorTextEmbeddingBuilder::new("org/unregistered");
    assert_eq!(builder.batch_size, 8);
  }
}
