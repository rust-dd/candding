//! The rerank score: one number for a (query, document) pair — the fourth output kind, beside `Encoder`'s dense
//! `(batch, seq, hidden)` tensor, `SparseEmbedding`'s index/value pairs and `MultiVectorEmbedding`'s per-token
//! matrix. Every prior kind takes one text and returns something about it; this one takes two texts, a query and
//! a document, and returns one number about the pair — see
//! `docs/superpowers/specs/2026-09-22-candding-phase-5a-design.md` for why that makes it a fourth kind rather
//! than a mode on an existing one, and `.superpowers/sdd/phase-5-facts.md` for what was measured about the four
//! checkpoints this phase's own catalog carries.

use std::cmp::Ordering;

use serde::Deserialize;
use serde::Serialize;

/// How a checkpoint's own head relates the number it reports to the raw output of its final projection — the
/// second of the three per-checkpoint facts Phase 5a's four checkpoints disagree on
/// (`registry::rerank::RerankEntry::score_activation`'s own doc names the measured citations for each variant).
/// Lives beside `RerankScore` rather than in the registry module, the same reason `multi_vector::MaskedRowFill`
/// lives beside `MultiVectorEmbedding` rather than in `registry::multi_vector`: this describes the value the
/// type itself carries, not only how a catalog entry is shaped.
///
/// **This is the trap the design document names by name.** A raw logit and a sigmoid-activated probability are
/// both plausible numbers in the same range for some inputs, so a port that guesses wrong here does not fail —
/// it only ranks documents differently, silently. That is exactly why this is a closed, per-checkpoint fact each
/// head reads from its own registry entry, never a formula `models::rerank` could apply uniformly for every
/// checkpoint at once.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ScoreActivation {
  /// The head's own raw projection output, unmodified. `cross-encoder/ms-marco-MiniLM-L6-v2`'s own
  /// `sbert_ce_default_activation_function: Identity`, confirmed by a live forward pass separating a relevant
  /// pair's `8.85` from an irrelevant pair's `-11.25` with nothing squashing either number.
  Identity,
  /// A sigmoid applied to the raw projection, bounding the reported score to `(0, 1)`.
  Sigmoid,
}

impl ScoreActivation {
  /// Turns a head's raw projection output into the number `RerankScore` actually carries — the one place either
  /// variant's own meaning is realized in arithmetic, called by every rerank head's own `forward` rather than
  /// inlined per head, so `roberta_classification::RobertaClassificationRerank` reads the identical formula
  /// `bert_pooler::BertPoolerRerank` proves against `cross-encoder/ms-marco-MiniLM-L6-v2`'s own live-measured
  /// logits. Plain `f32` arithmetic rather than a tensor op: by the time a head calls this, pooling
  /// and both projections have already reduced the row to one number, so there is no batch or device left for a
  /// tensor to describe.
  pub fn apply(self, raw: f32) -> f32 {
    match self {
      ScoreActivation::Identity => raw,
      ScoreActivation::Sigmoid => 1.0 / (1.0 + (-raw).exp()),
    }
  }
}

/// One relevance score for a single (query, document) pair.
///
/// Carries only the number — an `f32` — wrapped rather than returned bare, for two reasons neither a plain
/// `f32` nor a plain `Vec<f32>` batch gives a caller for free.
///
/// First, what the number *means* is not fixed the way a pooled dense vector's components always are:
/// `ScoreActivation`'s own doc names the trap directly — a raw logit and a sigmoid-activated probability are
/// both plausible numbers in the same range for some inputs. A named return type is the one place this crate can
/// put that warning where a caller reading `models::RerankModel::forward`'s own signature has to see it, beside
/// `registry::rerank::RerankEntry::score_activation`, the field that actually answers it per checkpoint — a bare
/// `f32` return would carry no such anchor at all.
///
/// Second, a caller's whole reason to hold a rerank score is to rerank a list — sort by it — and `f32` alone has
/// no total order (`NaN` breaks both `Ord` and a naive `partial_cmp().unwrap()`), so every call site would
/// otherwise repeat the same boilerplate, or risk a panic on a malformed input. `RerankScore` implements `Ord`
/// once, here: every `NaN`, of either sign, sorts below every number, and numbers sort as `f32::total_cmp` sorts
/// them. `Vec<RerankScore>::sort()` is ascending and never panics; a caller wanting the best match first reverses
/// it with `Reverse` or `.rev()`, and a `NaN` then ranks last on every platform. `f32::total_cmp` alone would
/// not: it puts a `NaN` whose sign bit is clear above `+inf`, and the sign bit of a `NaN` produced at runtime
/// depends on the platform (clear on Apple Silicon, set in x86's default `NaN`).
///
/// Carries no index and no reference back to the document it scored: a batch of pairs aligns by position with
/// the caller's own input list, the same convention `MultiVectorTextEmbedding::embed`'s own `Vec<
/// MultiVectorEmbedding>` and `SparseTextEmbedding`'s own `Vec<SparseEmbedding>` already use throughout this
/// crate — `TextCrossEncoder::rerank` hands back `Vec<RerankScore>` aligned with the caller's own document list
/// the identical way, rather than this type duplicating position information its own batch container
/// already carries for free.
#[derive(Clone, Copy, Debug)]
pub struct RerankScore {
  value: f32,
}

impl RerankScore {
  pub fn new(value: f32) -> Self {
    Self { value }
  }

  /// The raw number this score carries. Its meaning — a logit or a probability — is not stored on the value
  /// itself; see the type's own doc for why, and consult the checkpoint's own `ScoreActivation` to interpret it.
  pub fn value(&self) -> f32 {
    self.value
  }
}

impl PartialEq for RerankScore {
  fn eq(&self, other: &Self) -> bool {
    self.cmp(other) == Ordering::Equal
  }
}

impl Eq for RerankScore {}

impl PartialOrd for RerankScore {
  fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
    Some(self.cmp(other))
  }
}

impl Ord for RerankScore {
  /// Every `NaN` equals every other `NaN`, whatever the sign bit or payload, and sorts below every number, `-inf`
  /// included; two numbers compare by `f32::total_cmp`. The type's own doc says why a best-first sort needs this.
  fn cmp(&self, other: &Self) -> Ordering {
    match (self.value.is_nan(), other.value.is_nan()) {
      (true, true) => Ordering::Equal,
      (true, false) => Ordering::Less,
      (false, true) => Ordering::Greater,
      (false, false) => self.value.total_cmp(&other.value),
    }
  }
}

#[cfg(test)]
mod tests;
