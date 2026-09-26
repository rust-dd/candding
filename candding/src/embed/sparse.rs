//! Sparse text embeddings: a row of `(vocabulary index, weight)` pairs per text, over a model's own sparse
//! head, in place of a fixed-width dense vector.

mod build;
mod builder;

pub use builder::SparseTextEmbeddingBuilder;
use candle_core::DType;
use candle_core::Device;

use super::METAL_FORWARD_LOCK;
use super::batching;
use crate::error::Result;
use crate::models::EncoderInput;
use crate::models::SparseModel;
use crate::registry::sparse::SparseDescriptor;
use crate::sparse::SparseEmbedding;
use crate::tokenizer::TextTokenizer;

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

  /// The dtype the loaded weights are in, read back from the encoder's token embedding table
  /// (`SparseModel::weights_dtype`); `dtype` is the one the builder resolved and asked the loader for.
  pub fn weights_dtype(&self) -> DType {
    self.model.weights_dtype()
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
    self.embed_with(texts, batch_size, |model, input| model.forward(input))
  }

  /// The query-side counterpart of `embed`, through `SparseModel::forward_query` rather than `forward`:
  /// identical to `embed` for every head but `MiniCoil`, the one head whose own query weighting genuinely
  /// differs from its passage one (`models::sparse::minicoil::MiniCoilSparse::forward_query`'s own doc).
  /// Chunking, longest-first ordering and the all-empty-chunk guard are exactly `embed`'s own; only which trait
  /// method a chunk is handed to differs, which `embed_with` takes as a parameter rather than duplicating the
  /// rest of this method's own body a second time.
  pub fn embed_query<S: AsRef<str>>(
    &self,
    texts: &[S],
    batch_size: Option<usize>,
  ) -> Result<Vec<SparseEmbedding>> {
    self.embed_with(texts, batch_size, |model, input| model.forward_query(input))
  }

  fn embed_with<S: AsRef<str>>(
    &self,
    texts: &[S],
    batch_size: Option<usize>,
    forward: fn(&dyn SparseModel, &EncoderInput) -> Result<Vec<SparseEmbedding>>,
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
      rows.extend(self.embed_chunk(&chunk_texts, forward)?);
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
  fn embed_chunk(
    &self,
    texts: &[&str],
    forward: fn(&dyn SparseModel, &EncoderInput) -> Result<Vec<SparseEmbedding>>,
  ) -> Result<Vec<SparseEmbedding>> {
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
    forward(self.model.as_ref(), &input)
  }
}

#[cfg(test)]
mod tests;
