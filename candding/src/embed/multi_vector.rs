//! Multi-vector text embeddings: one `MultiVectorEmbedding` (many rows, not one pooled vector) per text, over a
//! model's own multi-vector head, parallel to `SparseTextEmbedding` in the sibling module.

mod build;
mod builder;

pub use builder::MultiVectorTextEmbeddingBuilder;
use candle_core::DType;
use candle_core::Device;

use super::METAL_FORWARD_LOCK;
use super::batching;
use crate::error::Result;
use crate::models::EncoderInput;
use crate::models::MultiVectorModel;
use crate::multi_vector::MultiVectorEmbedding;
use crate::registry::multi_vector::MultiVectorDescriptor;
use crate::tokenizer::TextTokenizer;

/// Which side of a late-interaction pair a batch is being embedded for. Decides both the template a text is
/// formatted with (`MultiVectorDescriptor::query_marker`/`document_marker`) and which tokenizer and model method
/// run it — `colbert-ir/colbertv2.0` and `answerdotai/answerai-colbert-small-v1` both need this decided at
/// tokenization time, not only at the point a caller picks `forward` vs `forward_query`
/// (`.superpowers/sdd/phase-4-facts.md`: query padding "is part of the model's contract... so the pipeline has
/// to know whether it is embedding a query or a document at tokenization time, rather than only at scoring
/// time"). `BAAI/bge-m3` names no marker and no fixed query length for either role, so both sides of this enum
/// resolve to the same tokenizer and the same `forward` call for it, unchanged from before this enum existed.
#[derive(Clone, Copy)]
enum Role {
  Query,
  Document,
}

/// A loaded multi-vector model ready to embed text. There is no pooling or Dense stack to run after the forward:
/// a `MultiVectorModel`'s own forward pass already projects and normalizes every row, so this pipeline is
/// format, tokenize, forward, collect — the same shape `SparseTextEmbedding` follows for the identical reason.
/// `query_tokenizer` is a second, independently built `TextTokenizer` rather than a runtime switch on one
/// tokenizer's own padding strategy: `colbert-ir/colbertv2.0` and `answerdotai/answerai-colbert-small-v1` both
/// need query batches padded to a fixed width with `[MASK]`, where document batches pad to their own batch's
/// longest row as usual, and a single `TextTokenizer` carries one padding strategy for its own lifetime. On
/// Metal the whole chunk body runs under `METAL_FORWARD_LOCK`, the same lock `TextEmbedding` and
/// `SparseTextEmbedding` both take; on CPU no lock is taken.
pub struct MultiVectorTextEmbedding {
  model: Box<dyn MultiVectorModel>,
  tokenizer: TextTokenizer,
  query_tokenizer: TextTokenizer,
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
    query_tokenizer: TextTokenizer,
    descriptor: MultiVectorDescriptor,
    device: Device,
    dtype: DType,
    batch_size: usize,
  ) -> Self {
    Self {
      model,
      tokenizer,
      query_tokenizer,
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

  /// The dtype the loaded weights are in, read back from the encoder's token embedding table
  /// (`MultiVectorModel::weights_dtype`); `dtype` is the one the builder resolved and asked the loader for.
  pub fn weights_dtype(&self) -> DType {
    self.model.weights_dtype()
  }

  /// Token counts per text after truncation, special tokens included, without a query or document marker —
  /// mirrors `TextEmbedding::token_count`'s own "without templates" convention, over the same document-side
  /// tokenizer `embed` itself uses when no marker is configured (`BAAI/bge-m3`).
  pub fn token_count<S: AsRef<str>>(&self, texts: &[S]) -> Result<Vec<usize>> {
    let refs: Vec<&str> = texts.iter().map(|t| t.as_ref()).collect();
    self.tokenizer.count(&refs)
  }

  /// The document side, the same rows as `passage_embed`. Batches of `batch_size` (the builder's value when
  /// `None`) are sorted longest-first, then restored to the caller's order.
  pub fn embed<S: AsRef<str>>(
    &self,
    texts: &[S],
    batch_size: Option<usize>,
  ) -> Result<Vec<MultiVectorEmbedding>> {
    self.passage_embed(texts, batch_size)
  }

  /// The document side: the document marker, where the checkpoint has one, and the document tokenizer.
  pub fn passage_embed<S: AsRef<str>>(
    &self,
    texts: &[S],
    batch_size: Option<usize>,
  ) -> Result<Vec<MultiVectorEmbedding>> {
    self.embed_with(texts, batch_size, Role::Document)
  }

  /// The query side: the query marker and, for a checkpoint with a fixed query length, its `[MASK]`-padded
  /// tokenizer; the passage rows for `BAAI/bge-m3`, which has neither.
  pub fn query_embed<S: AsRef<str>>(
    &self,
    texts: &[S],
    batch_size: Option<usize>,
  ) -> Result<Vec<MultiVectorEmbedding>> {
    self.embed_with(texts, batch_size, Role::Query)
  }

  fn embed_with<S: AsRef<str>>(
    &self,
    texts: &[S],
    batch_size: Option<usize>,
    role: Role,
  ) -> Result<Vec<MultiVectorEmbedding>> {
    if texts.is_empty() {
      return Ok(Vec::new());
    }
    let batch_size = batch_size.unwrap_or(self.batch_size).max(1);
    let formatted = self.formatted(role, texts);
    let refs: Vec<&str> = formatted.iter().map(String::as_str).collect();
    let tokenizer = self.tokenizer_for(role);
    let lengths = tokenizer.count(&refs)?;
    let order = batching::sorted_indices(&lengths);
    let mut rows = Vec::with_capacity(texts.len());
    for chunk in order.chunks(batch_size) {
      let chunk_texts: Vec<&str> = chunk.iter().map(|i| refs[*i]).collect();
      rows.extend(self.embed_chunk(&chunk_texts, tokenizer, role)?);
    }
    Ok(batching::restore(&order, rows))
  }

  /// The marker for `role`, prepended by plain concatenation — `MultiVectorDescriptor::query_marker`/
  /// `document_marker` already carry their own trailing space (`"[unused0] "`), matching the reference's own
  /// literal prompt string exactly (`.superpowers/sdd/phase-4-facts.md` §1.2: `prompts.query = "[unused0] "`,
  /// applied by concatenation, not a `{text}`-style template substitution), so this is `format!("{marker}{
  /// text}")`, never a second space inserted here. `None` (`BAAI/bge-m3`) leaves the text untouched.
  fn formatted<S: AsRef<str>>(&self, role: Role, texts: &[S]) -> Vec<String> {
    let marker = match role {
      Role::Query => self.descriptor.query_marker.as_deref(),
      Role::Document => self.descriptor.document_marker.as_deref(),
    };
    texts
      .iter()
      .map(|t| match marker {
        Some(marker) => format!("{marker}{}", t.as_ref()),
        None => t.as_ref().to_string(),
      })
      .collect()
  }

  fn tokenizer_for(&self, role: Role) -> &TextTokenizer {
    match role {
      Role::Query => &self.query_tokenizer,
      Role::Document => &self.tokenizer,
    }
  }

  /// Mirrors `SparseTextEmbedding::embed_chunk`'s own zero-token guard: a chunk whose every text tokenizes to
  /// zero real tokens never reaches `tokenizer.encode`, whose padded `(batch, seq)` tensors would otherwise have
  /// a zero `seq` and, on Metal, fail to allocate at all. Unreachable in practice once a marker is configured
  /// (`"[unused1] " + ""` is non-empty text and floors at three real tokens, `[CLS] [unused1] [SEP]`), the same
  /// way `BAAI/bge-m3`'s own tokenizer never produces zero either — kept anyway, since it costs nothing and
  /// protects a future entry whose tokenizer does.
  fn embed_chunk(
    &self,
    texts: &[&str],
    tokenizer: &TextTokenizer,
    role: Role,
  ) -> Result<Vec<MultiVectorEmbedding>> {
    if tokenizer.count(texts)?.iter().all(|&count| count == 0) {
      let empty = MultiVectorEmbedding::from_rows(self.model.dim(), Vec::<Vec<f32>>::new());
      return Ok(vec![empty; texts.len()]);
    }
    let _guard = self.device.is_metal().then(|| {
      METAL_FORWARD_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
    });
    let batch = tokenizer.encode(texts, &self.device)?;
    let input = EncoderInput {
      input_ids: &batch.input_ids,
      attention_mask: &batch.attention_mask,
      token_type_ids: &batch.token_type_ids,
      lengths: &batch.lengths,
    };
    match role {
      Role::Query => self.model.forward_query(&input),
      Role::Document => self.model.forward(&input),
    }
  }
}

#[cfg(test)]
mod tests;
