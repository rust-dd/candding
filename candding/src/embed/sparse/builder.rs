//! `SparseTextEmbeddingBuilder`, split out of `sparse.rs` the same way `MultiVectorTextEmbeddingBuilder` and
//! `TextCrossEncoderBuilder` are split out of their own pipelines' files.

use std::fs;

use candle_core::DType;
use candle_core::Device;

use super::SparseTextEmbedding;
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
use crate::registry::Catalog;
use crate::registry::sparse::SparseDescriptor;
use crate::tokenizer::TextTokenizer;
use crate::tokenizer::read_pad_token;
use crate::weights;

/// Eight, not the dense pipeline's thirty-two, and not because a larger batch would run out of memory on this project's 36 GiB shared machine: even the dense pipeline's own default of 32, applied to SPLADE's own transient `(batch, CHUNK, vocab)` logits chunk (`models::sparse::splade`'s `CHUNK = 64`, over its 30522-entry vocabulary), peaks at `32 × 64 × 30522 × 4 = 250 036 224` bytes (238.45 MiB) — about 150× headroom on this machine, so memory never forced going below 32, let alone down to 8.
///
/// The real basis is comparable peaks between the two pipelines' own defaults. SPLADE's per-row chunk costs `64 × 30522 × 4 = 7 813 632` bytes (7.45 MiB), against `512 × 768 × 4 = 1 572 864` bytes (1.50 MiB) per row for the per-row hidden states SPLADE's own encoder already produces at its 512-token cap and 768 hidden width — the same tensor the dense pipeline would hold for this encoder — about five times larger per row, and growing with the vocabulary rather than the hidden width: bge-m3's 250 002-wide vocabulary would cost about `64 × 250002 × 4 = 64 000 512` bytes (61.04 MiB) per row at the same chunk size, had its head worked this way.
///
/// Eight keeps this pipeline's own peak chunk, `8 × 64 × 30522 × 4 = 62 509 056` bytes (59.61 MiB), close to the dense pipeline's own peak per-row-hidden-states total at its default of 32, `32 × 1 572 864 = 50 331 648` bytes (48.00 MiB) — about a quarter larger rather than several times larger, which sixteen (119.23 MiB) or thirty-two (238.45 MiB) applied to this same chunk would be. Eight is a conservative default chosen to keep that comparison close, not a ceiling this machine's own memory actually imposes.
///
/// `naver/splade-code-06B` registered a heavier entry after this default was chosen: its own peak chunk at the same batch of 8 is `8 × 64 × 151936 × 4 = 311 164 928` bytes (296.75 MiB, `models::sparse::splade_tied`'s own `CHUNK` doc), about five times SPLADE's 59.61 MiB above, still well inside this machine's headroom under the one-heavy-job-at-a-time rule. The comparison above no longer describes this pipeline's own heaviest entry, but its conclusion is unchanged: eight was never a memory ceiling here, so a heavier entry landing afterward does not by itself call for a smaller one.
const DEFAULT_BATCH_SIZE: usize = 8;

pub struct SparseTextEmbeddingBuilder {
  spec: String,
  revision: String,
  device: Option<Device>,
  dtype: Option<DType>,
  max_length: Option<usize>,
  batch_size: usize,
  descriptor: Option<SparseDescriptor>,
}

impl SparseTextEmbeddingBuilder {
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

  /// Supplies or overrides the descriptor, for a sparse head outside the registry. Without this, an id the
  /// registry does not carry is refused: unlike the dense builder, there is no snapshot convention that names a
  /// checkpoint's own `SparseHead` or vocabulary size.
  pub fn descriptor(mut self, descriptor: SparseDescriptor) -> Self {
    self.descriptor = Some(descriptor);
    self
  }

  pub fn build(self) -> Result<SparseTextEmbedding> {
    let overridden = self.descriptor.is_some();
    let descriptor = match self.descriptor {
      Some(descriptor) => descriptor,
      None => {
        registry::sparse::lookup(&self.spec).ok_or_else(|| CanddingError::UnregisteredModel {
          id: self.spec.clone(),
          catalog: Catalog::Sparse,
        })?
      }
    };
    // A registry hit already carries the entry's own canonical spelling; an override keeps the caller's spec
    // untouched, since the descriptor and the spec are independently supplied.
    let spec = if overridden {
      self.spec.as_str()
    } else {
      descriptor.id.as_str()
    };
    build::reject_computed_entry(&descriptor)?;
    let source = ModelSource::parse(spec, &self.revision);
    let dir = hub::resolve(&source, descriptor.weights)?;
    let files = loader::discover(&dir, loader::Pipeline::Sparse)?;
    let config_json = fs::read_to_string(&files.config)?;
    let device = match self.device {
      Some(device) => device,
      None => device::auto()?,
    };
    let dtype = resolve_dtype(&self.spec, self.dtype, DType::F32, &device)?;
    build::reject_unsupported_sparse_dtype(&self.spec, dtype, descriptor.dtype_backends, &device)?;
    tracing::info!(model = %self.spec, device = device::describe(&device), dtype = dtype.as_str(), "loading sparse model");
    let vb = unsafe { weights::var_builder(&files.weights, dtype, &device)? };
    let minicoil_side = build::resolve_minicoil_side(&descriptor)?;
    let minicoil_files = minicoil_side.as_ref().map(|side| models::MiniCoilFiles {
      matrix: &side.matrix,
      vocab: &side.vocab,
      stopwords: &side.stopwords,
    });
    let model = models::load_sparse(
      descriptor.head,
      &config_json,
      vb,
      &files.tokenizer,
      files.sparse_linear.as_deref(),
      minicoil_files,
    )?;
    let max_length = self
      .max_length
      .unwrap_or(descriptor.default_max_length)
      .min(model.max_position_embeddings());
    let pad = read_pad_token(&config_json, files.tokenizer_config.as_deref())?;
    let tokenizer = TextTokenizer::from_file(&files.tokenizer, max_length, pad)?;
    Ok(SparseTextEmbedding::new(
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
