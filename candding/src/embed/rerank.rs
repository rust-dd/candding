//! `TextCrossEncoder`: one relevance score per (query, document) pair, over a model's own rerank head — the
//! fourth pipeline in this module, parallel to `SparseTextEmbedding` and `MultiVectorTextEmbedding`. Named after
//! the architecture rather than after `RerankScore`/`crate::rerank` the way those two match their own output
//! type's module name, because `docs/superpowers/specs/2026-09-08-candding-design.md` already commits to this
//! name and signature (`TextCrossEncoder::rerank(query, &docs, batch_size)`) before this milestone's own rerank
//! module existed to name a sibling after.

mod build;
mod builder;

pub use builder::TextCrossEncoderBuilder;
use candle_core::DType;
use candle_core::Device;

use super::METAL_FORWARD_LOCK;
use crate::error::Result;
use crate::models::EncoderInput;
use crate::models::RerankModel;
use crate::registry::rerank::RerankDescriptor;
use crate::rerank::RerankScore;
use crate::tokenizer::TextTokenizer;

/// A loaded rerank model ready to score pairs. `query` is one text, `documents` many — the shape a real reranking
/// call has (one search query, a candidate list to reorder), which `crate::tokenizer::TextTokenizer::encode_pairs`
/// already accepts as a flat `&[(&str, &str)]` without this pipeline inventing a second tokenizer entry point for
/// it. Unlike `MultiVectorTextEmbedding`, there is no separate query-side tokenizer or role-dependent template:
/// `RerankModel::forward`'s own doc explains why a pair is already fully formed by the time it reaches the model,
/// so one `TextTokenizer` and one forward entry point serve every call.
///
/// Batches are chunked in the caller's own order rather than sorted longest-first the way `TextEmbedding`/
/// `MultiVectorTextEmbedding` both sort their inputs: those two pool many independent, often wildly
/// different-length texts, where sorting avoids padding most of a batch out to one outlier's width. Here every
/// pair in one call shares the same query, and a caller's own candidate list (a first-stage retriever's top-k) is
/// typically comparable in length already, so the marginal padding this would save is smaller, and a real
/// length-aware sort would need a pair-aware token count `TextTokenizer` does not expose today
/// (`encode_pairs` counts by encoding, not a separate cheap pass). Simplicity now, over an optimization nothing
/// in this milestone's own scope asks for; a `count_pairs` entry point would be the natural way to add it later.
pub struct TextCrossEncoder {
  model: Box<dyn RerankModel>,
  tokenizer: TextTokenizer,
  descriptor: RerankDescriptor,
  device: Device,
  dtype: DType,
  batch_size: usize,
}

impl TextCrossEncoder {
  pub fn builder(spec: impl Into<String>) -> TextCrossEncoderBuilder {
    TextCrossEncoderBuilder::new(spec)
  }

  /// Refuses a tokenizer whose `max_length` leaves a pair no room for a real token
  /// (`TextTokenizer::require_pair_room`), so a builder handed too small a `max_length` fails when it builds
  /// rather than on the first call.
  pub(crate) fn new(
    model: Box<dyn RerankModel>,
    tokenizer: TextTokenizer,
    descriptor: RerankDescriptor,
    device: Device,
    dtype: DType,
    batch_size: usize,
  ) -> Result<Self> {
    tokenizer.require_pair_room()?;
    Ok(Self {
      model,
      tokenizer,
      descriptor,
      device,
      dtype,
      batch_size,
    })
  }

  pub fn descriptor(&self) -> &RerankDescriptor {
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

  /// One `RerankScore` per document, aligned by position with `documents` — never sorted by relevance here, the
  /// same "a batch aligns by position with the caller's own input list" convention `RerankScore`'s own doc states
  /// for every batch this crate returns. Sorting (best match first) is the caller's own job, exactly what
  /// `RerankScore: Ord` exists for.
  pub fn rerank<S: AsRef<str>>(
    &self,
    query: &str,
    documents: &[S],
    batch_size: Option<usize>,
  ) -> Result<Vec<RerankScore>> {
    if documents.is_empty() {
      return Ok(Vec::new());
    }
    let batch_size = batch_size.unwrap_or(self.batch_size).max(1);
    let mut scores = Vec::with_capacity(documents.len());
    for chunk in documents.chunks(batch_size) {
      let pairs: Vec<(&str, &str)> = chunk.iter().map(|d| (query, d.as_ref())).collect();
      scores.extend(self.score_chunk(&pairs)?);
    }
    Ok(scores)
  }

  /// Token counts per document after truncation, `query` included and pair special tokens counted — the length a
  /// real `rerank` call for this `query` would encode each pair to, mirroring `TextEmbedding::token_count`'s own
  /// "what the pipeline actually sees" convention. Built from `encode_pairs`'s own `EncodedBatch::lengths` rather
  /// than a second, dedicated counting entry point on `TextTokenizer`: that field already is the real-token count
  /// per row, computed by the identical encode-and-truncate path `rerank` itself runs, so counting it a different
  /// way would risk the two disagreeing instead of guaranteeing they cannot.
  pub fn pair_token_count<S: AsRef<str>>(
    &self,
    query: &str,
    documents: &[S],
  ) -> Result<Vec<usize>> {
    let pairs: Vec<(&str, &str)> = documents.iter().map(|d| (query, d.as_ref())).collect();
    Ok(
      self
        .tokenizer
        .encode_pairs(&pairs, self.descriptor.pair_truncation, &self.device)?
        .lengths,
    )
  }

  /// On Metal the whole chunk body runs under `METAL_FORWARD_LOCK`, the same lock `TextEmbedding`/
  /// `SparseTextEmbedding`/`MultiVectorTextEmbedding` all take; on CPU no lock is taken.
  fn score_chunk(&self, pairs: &[(&str, &str)]) -> Result<Vec<RerankScore>> {
    let _guard = self.device.is_metal().then(|| {
      METAL_FORWARD_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
    });
    let batch =
      self
        .tokenizer
        .encode_pairs(pairs, self.descriptor.pair_truncation, &self.device)?;
    let input = EncoderInput {
      input_ids: &batch.input_ids,
      attention_mask: &batch.attention_mask,
      token_type_ids: &batch.token_type_ids,
      lengths: &batch.lengths,
    };
    self.model.forward(&input)
  }
}

#[cfg(test)]
mod tests;
