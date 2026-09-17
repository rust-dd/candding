//! Sparse text embeddings: a row of `(vocabulary index, weight)` pairs per text, over a model's own sparse
//! head, in place of a fixed-width dense vector.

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
use crate::models::SparseModel;
use crate::registry;
use crate::registry::DtypeSupport;
use crate::registry::Support;
use crate::registry::sparse::SparseDescriptor;
use crate::sparse::SparseEmbedding;
use crate::tokenizer::TextTokenizer;
use crate::tokenizer::read_pad_token;
use crate::weights;

/// A loaded sparse model ready to embed text. There is no pooling, Dense stack or normalization step to run
/// after the forward: a `SparseModel`'s own forward pass already is the whole postprocessing, so this pipeline
/// is tokenize, forward, collect. On Metal the whole chunk body runs under `METAL_FORWARD_LOCK`, the same lock
/// `TextEmbedding` takes, since encoding onto the device and the forward both allocate from its shared buffer
/// pool; on CPU no lock is taken, so callers on separate threads are not serialized.
pub struct SparseTextEmbedding {
  model: Box<dyn SparseModel>,
  tokenizer: TextTokenizer,
  descriptor: SparseDescriptor,
  device: Device,
  dtype: DType,
  batch_size: usize,
}

impl SparseTextEmbedding {
  pub fn builder(spec: impl Into<String>) -> SparseTextEmbeddingBuilder {
    SparseTextEmbeddingBuilder::new(spec)
  }

  pub(crate) fn new(
    model: Box<dyn SparseModel>,
    tokenizer: TextTokenizer,
    descriptor: SparseDescriptor,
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

  pub fn descriptor(&self) -> &SparseDescriptor {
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

  /// Embeds texts as they are. Batches of `batch_size` (the builder's value when `None`) are sorted
  /// longest-first so each one pads as little as possible, then restored to the caller's own order.
  pub fn embed<S: AsRef<str>>(
    &self,
    texts: &[S],
    batch_size: Option<usize>,
  ) -> Result<Vec<SparseEmbedding>> {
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
      rows.extend(self.embed_chunk(&chunk_texts)?);
    }
    Ok(batching::restore(&order, rows))
  }

  /// A chunk whose every text tokenizes to zero real tokens (`naver/splade-code-06B`'s tokenizer does this for
  /// the empty string, unlike every other catalog tokenizer, which always inserts at least one floor token) is
  /// never handed to `self.tokenizer.encode`: that call builds its padded `(batch, seq)` tensors directly on
  /// `self.device` with `Tensor::from_vec`, and a chunk this empty makes `seq` zero too, so the tensor has zero
  /// elements overall. candle's Metal backend refuses to allocate a zero-byte buffer at all — measured directly,
  /// independent of this model or of memory pressure, as `Metal error Failed to create metal resource: Buffer`
  /// on `Tensor::from_vec(Vec::<u32>::new(), (1, 0), &metal_device)` alone — where the CPU backend has no such
  /// restriction. This is why `sorted_indices`' own longest-first grouping can turn a batch that mixes one empty
  /// text among several real ones (safe: the padded chunk's `seq` comes from a real row) into a batch that is
  /// dangerous only once the empty rows end up alone in their own trailing chunk, which is exactly what happens
  /// for a 9-fixture call at this pipeline's own default batch size of 8. Checked with `count`, which never
  /// builds a tensor or touches a device at all, so it is safe to call before deciding whether `encode` is.
  fn embed_chunk(&self, texts: &[&str]) -> Result<Vec<SparseEmbedding>> {
    if self.tokenizer.count(texts)?.iter().all(|&count| count == 0) {
      return Ok(vec![SparseEmbedding::from_pairs([]); texts.len()]);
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
    self.model.forward(&input)
  }
}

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
      None => registry::sparse::lookup(&self.spec)
        .ok_or_else(|| CanddingError::UnregisteredSparseModel(self.spec.clone()))?,
    };
    // A registry hit already carries the entry's own canonical spelling; an override keeps the caller's spec
    // untouched, since the descriptor and the spec are independently supplied.
    let spec = if overridden {
      self.spec.as_str()
    } else {
      descriptor.id.as_str()
    };
    let source = ModelSource::parse(spec, &self.revision);
    let dir = hub::resolve(&source, descriptor.weights)?;
    let files = loader::discover(&dir, loader::Pipeline::Sparse)?;
    let config_json = fs::read_to_string(&files.config)?;
    let device = match self.device {
      Some(device) => device,
      None => device::auto()?,
    };
    let dtype = resolve_dtype(&self.spec, self.dtype, DType::F32, &device)?;
    reject_unsupported_sparse_dtype(&self.spec, dtype, descriptor.dtypes, &device)?;
    tracing::info!(model = %self.spec, device = device::describe(&device), dtype = dtype.as_str(), "loading sparse model");
    let vb = unsafe { weights::var_builder(&files.weights, dtype, &device)? };
    let minicoil_side = resolve_minicoil_side(&descriptor)?;
    let minicoil_files = minicoil_side.as_ref().map(|side| models::MiniCoilFiles {
      matrix: &side.matrix,
      vocab: &side.vocab,
      stopwords: &side.stopwords,
      tokenizer: &files.tokenizer,
    });
    let model = models::load_sparse(
      descriptor.head,
      &config_json,
      vb,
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

/// `SparseHead::MiniCoil`'s own per-word matrix, vocabulary and stopword list live in a second repository
/// (`descriptor.head_source`), never the one the builder's own `spec`/`descriptor.id` names — that one is always
/// the encoder's own, `jinaai/jina-embeddings-v2-small-en`. `None` for every other head, which names no
/// `head_source` at all. A free function rather than a `SparseTextEmbeddingBuilder` method: it reads nothing
/// from `self`, and `build`'s own `self.device` is already moved out of `self` by the time this would run, so a
/// method taking `&self` here would borrow a value one of its own fields had already moved past. `Npy` is
/// hardcoded rather than read from the descriptor: nothing about a `head_source` today is any other format,
/// since a head whose extra file needs a different one keeps it beside its own encoder instead, the way
/// `BAAI/bge-m3`'s `sparse_linear.pt` already does. The second repository's own revision is always `"main"`:
/// nothing in the builder's own API lets a caller pin one independently of the encoder's `revision`, and no
/// registered entry needs that yet.
fn resolve_minicoil_side(
  descriptor: &SparseDescriptor,
) -> Result<Option<loader::MiniCoilSideFiles>> {
  if descriptor.head != models::SparseHead::MiniCoil {
    return Ok(None);
  }
  let head_source = descriptor
    .head_source
    .as_deref()
    .ok_or(CanddingError::MissingHeadSource)?;
  let source = ModelSource::parse(head_source, "main");
  let dir = hub::resolve(&source, crate::registry::WeightsFormat::Npy)?;
  Ok(Some(loader::discover_minicoil_files(&dir)?))
}

/// The sparse counterpart of `builder::reject_unsupported_dtype`: a catalog entry marks a dtype `Unsupported`
/// when its own numbers do not survive it on any device, and `accel_only_dtypes` marks the one combination
/// neither `DtypeSupport` nor `Support` can say on its own — a dtype this checkpoint computes correctly on an
/// accelerator and not on the CPU. `BAAI/bge-m3`'s own F16 run panics on the `long` fixture on the CPU while
/// clearing every fixture on Metal (`registry::sparse`'s own doc), exactly this hazard; loading it anyway on the
/// CPU would hand back that panic instead of a named error.
fn reject_unsupported_sparse_dtype(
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
  if device.is_cpu() && registry::sparse::dtype_needs_accelerator(model, dtype) {
    return Err(CanddingError::UnsupportedOnDevice {
      model: model.to_string(),
      device: "cpu".to_string(),
      op: format!(
        "{} matmul for this checkpoint (it panics there)",
        dtype.as_str()
      ),
    });
  }
  Ok(())
}

#[cfg(test)]
mod tests;
