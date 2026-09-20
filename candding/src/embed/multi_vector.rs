//! Multi-vector text embeddings: one `MultiVectorEmbedding` (many rows, not one pooled vector) per text, over a
//! model's own multi-vector head, parallel to `SparseTextEmbedding` in the sibling module.

mod build;

use std::fs;

use candle_core::DType;
use candle_core::Device;

use super::METAL_FORWARD_LOCK;
use super::batching;
use super::builder::resolve_dtype;
use crate::device;
use crate::error::CanddingError;
use crate::error::Result;
use crate::hub;
use crate::hub::ModelSource;
use crate::loader;
use crate::models;
use crate::models::EncoderInput;
use crate::models::MultiVectorModel;
use crate::multi_vector::MultiVectorEmbedding;
use crate::registry;
use crate::registry::multi_vector::MultiVectorDescriptor;
use crate::tokenizer::TextTokenizer;
use crate::tokenizer::read_pad_token;
use crate::weights;

/// A loaded multi-vector model ready to embed text. There is no pooling or Dense stack to run after the forward:
/// a `MultiVectorModel`'s own forward pass already projects and normalizes every row, so this pipeline is
/// tokenize, forward, collect — the same shape `SparseTextEmbedding` follows for the identical reason. On Metal
/// the whole chunk body runs under `METAL_FORWARD_LOCK`, the same lock `TextEmbedding` and `SparseTextEmbedding`
/// both take; on CPU no lock is taken.
pub struct MultiVectorTextEmbedding {
  model: Box<dyn MultiVectorModel>,
  tokenizer: TextTokenizer,
  descriptor: MultiVectorDescriptor,
  device: Device,
  dtype: DType,
  batch_size: usize,
}

impl MultiVectorTextEmbedding {
  pub fn builder(spec: impl Into<String>) -> MultiVectorTextEmbeddingBuilder {
    MultiVectorTextEmbeddingBuilder::new(spec)
  }

  #[allow(clippy::too_many_arguments)]
  pub(crate) fn new(
    model: Box<dyn MultiVectorModel>,
    tokenizer: TextTokenizer,
    descriptor: MultiVectorDescriptor,
    device: Device,
    dtype: DType,
    batch_size: usize,
  ) -> Self {
    Self {
      model,
      tokenizer,
      descriptor,
      device,
      dtype,
      batch_size,
    }
  }

  pub fn descriptor(&self) -> &MultiVectorDescriptor {
    &self.descriptor
  }

  pub fn max_length(&self) -> usize {
    self.tokenizer.max_length()
  }

  pub fn device(&self) -> &Device {
    &self.device
  }

  pub fn dtype(&self) -> DType {
    self.dtype
  }

  /// Token counts per text after truncation, special tokens included.
  pub fn token_count<S: AsRef<str>>(&self, texts: &[S]) -> Result<Vec<usize>> {
    let refs: Vec<&str> = texts.iter().map(|t| t.as_ref()).collect();
    self.tokenizer.count(&refs)
  }

  /// Embeds texts as documents. Batches of `batch_size` (the builder's value when `None`) are sorted
  /// longest-first so each one pads as little as possible, then restored to the caller's own order.
  pub fn embed<S: AsRef<str>>(
    &self,
    texts: &[S],
    batch_size: Option<usize>,
  ) -> Result<Vec<MultiVectorEmbedding>> {
    self.embed_with(texts, batch_size, |model, input| model.forward(input))
  }

  /// The query-side counterpart of `embed`, through `MultiVectorModel::forward_query` rather than `forward`:
  /// identical to `embed` for `BAAI/bge-m3` today (its own head marks no distinction between a query and a
  /// document, `.superpowers/sdd/phase-4-facts.md` §5.3), a real second formula for the checkpoints Part 3 adds.
  pub fn embed_query<S: AsRef<str>>(
    &self,
    texts: &[S],
    batch_size: Option<usize>,
  ) -> Result<Vec<MultiVectorEmbedding>> {
    self.embed_with(texts, batch_size, |model, input| model.forward_query(input))
  }

  fn embed_with<S: AsRef<str>>(
    &self,
    texts: &[S],
    batch_size: Option<usize>,
    forward: fn(&dyn MultiVectorModel, &EncoderInput) -> Result<Vec<MultiVectorEmbedding>>,
  ) -> Result<Vec<MultiVectorEmbedding>> {
    if texts.is_empty() {
      return Ok(Vec::new());
    }
    let batch_size = batch_size.unwrap_or(self.batch_size).max(1);
    let refs: Vec<&str> = texts.iter().map(|t| t.as_ref()).collect();
    let lengths = self.tokenizer.count(&refs)?;
    let order = batching::sorted_indices(&lengths);
    let mut rows = Vec::with_capacity(texts.len());
    for chunk in order.chunks(batch_size) {
      let chunk_texts: Vec<&str> = chunk.iter().map(|i| refs[*i]).collect();
      rows.extend(self.embed_chunk(&chunk_texts, forward)?);
    }
    Ok(batching::restore(&order, rows))
  }

  /// Mirrors `SparseTextEmbedding::embed_chunk`'s own zero-token guard: a chunk whose every text tokenizes to
  /// zero real tokens never reaches `self.tokenizer.encode`, whose padded `(batch, seq)` tensors would otherwise
  /// have a zero `seq` and, on Metal, fail to allocate at all. `BAAI/bge-m3`'s own tokenizer never produces this
  /// (every input floors at `<s></s>`, two tokens), but the guard costs nothing to keep and protects a future
  /// multi-vector entry whose tokenizer does.
  fn embed_chunk(
    &self,
    texts: &[&str],
    forward: fn(&dyn MultiVectorModel, &EncoderInput) -> Result<Vec<MultiVectorEmbedding>>,
  ) -> Result<Vec<MultiVectorEmbedding>> {
    if self.tokenizer.count(texts)?.iter().all(|&count| count == 0) {
      let empty = MultiVectorEmbedding::from_rows(self.model.dim(), Vec::<Vec<f32>>::new());
      return Ok(vec![empty; texts.len()]);
    }
    let _guard = self.device.is_metal().then(|| {
      METAL_FORWARD_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
    });
    let batch = self.tokenizer.encode(texts, &self.device)?;
    let input = EncoderInput {
      input_ids: &batch.input_ids,
      attention_mask: &batch.attention_mask,
      token_type_ids: &batch.token_type_ids,
      lengths: &batch.lengths,
    };
    forward(self.model.as_ref(), &input)
  }
}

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

  /// Capped at the model's `max_position_embeddings` when building.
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
    )?;
    let max_length = self
      .max_length
      .unwrap_or(descriptor.default_max_length)
      .min(model.max_position_embeddings());
    let pad = read_pad_token(&config_json, files.tokenizer_config.as_deref())?;
    let tokenizer = TextTokenizer::from_file(&files.tokenizer, max_length, pad)?;
    Ok(MultiVectorTextEmbedding::new(
      model,
      tokenizer,
      descriptor,
      device,
      dtype,
      self.batch_size,
    ))
  }
}

#[cfg(test)]
mod tests;
