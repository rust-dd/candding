//! How a checkpoint's own reference reduces `late_interaction_score`'s sum into the number it actually reports.
//! Split out of `multi_vector.rs` to keep that file under the house 300-line cap, the same reason the type and
//! the plain reduction already live beside a `tests` submodule of their own rather than everything in one file.
//!
//! `.superpowers/sdd/phase-4-facts.md` §5.3 versus §1.4: `BAAI/bge-m3`'s own embedder divides the MaxSim sum by
//! the real, unpadded query length by default (`FlagEmbedding`'s `colbert_score`, `scores = torch.sum(scores) /
//! q_reps.size(0)`); the libraries serving both Stanford-ColBERT-style checkpoints Part 3 adds later default to
//! the plain sum instead (`sentence-transformers`' own `similarity_fn_name` default is `"maxsim"`, not the
//! `"meanmaxsim"` variant that divides). A single scoring function returning one number for both would be right
//! for one convention and wrong for the other by a factor of the query length, so this is per-checkpoint data —
//! `registry::multi_vector::MultiVectorEntry::score_reduction` — carried through to a real function here, the
//! same way `keeps_cls_row` is per-checkpoint data carried through to `models::multi_vector::m3_colbert`'s own
//! narrow rather than a rule either module could bake in for every head at once.

use super::EMPTY_DOCUMENT_SCORE;
use super::MaskedRowFill;
use super::MultiVectorEmbedding;
use super::late_interaction_score;

/// Which formula a checkpoint's own reference reports as its late-interaction score, beyond the plain MaxSim sum
/// `late_interaction_score` computes. `Sum` is that plain sum, unscaled — both Stanford-ColBERT-style checkpoints'
/// own default, and the catalog's own majority (`colbert-ir/colbertv2.0`, `answerdotai/answerai-colbert-small-v1`).
/// `MeanByQueryLength` divides it by the query's real (non-padded) row count — `BAAI/bge-m3`'s own default, the
/// catalog's third entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ScoreReduction {
  Sum,
  MeanByQueryLength,
}

impl ScoreReduction {
  /// `sum` is `late_interaction_score`'s own return value for a real (non-empty-document) comparison;
  /// `real_query_rows` is the query's own real row count, the divisor `MeanByQueryLength` needs. A `sum` computed
  /// from zero real query rows is already `0.0` (`late_interaction_score`'s own defined answer for "a sum with
  /// nothing in it"), so `MeanByQueryLength` leaves that case unscaled rather than dividing zero by zero into a
  /// `NaN` — the reference's own `torch.sum(scores) / q_reps.size(0)` would do exactly that for a query tensor
  /// with no rows at all, a degenerate input neither side's own formula is written to define cleanly.
  fn apply(self, sum: f32, real_query_rows: usize) -> f32 {
    match (self, real_query_rows) {
      (ScoreReduction::Sum, _) => sum,
      (ScoreReduction::MeanByQueryLength, 0) => sum,
      (ScoreReduction::MeanByQueryLength, rows) => sum / rows as f32,
    }
  }
}

/// `late_interaction_score`, then this checkpoint's own `reduction` applied to the result — the function a caller
/// scoring a real catalog entry's vectors should call instead of the bare reduction, so the entry's own
/// `score_reduction` is never silently dropped on the floor between the registry and the number a caller reads.
/// `masked_document_row_fill` is the same kind of per-entry data, read from `MultiVectorEntry::
/// masked_document_row_fill` the identical way `reduction` is read from `score_reduction` — a real producer
/// (the registry) supplies it on every call, unlike the two masks this function does not accept (below), so it is
/// not the "no caller can supply one" gap those are. Its own effect stays latent through this function today for
/// the same reason: with no document mask ever reaching `late_interaction_score` from here, the fill value it
/// selects is never read (`late_interaction_score`'s own body only consults it for a row `document_is_real`
/// reports `false`, which cannot happen when `document_mask` is always `None`). Threaded through anyway, the same
/// forward-looking reasoning `reduction` itself was threaded through before this catalog's own scoring had a
/// caller — see `multi_vector::tests::scoring` for where the two `MaskedRowFill` variants are proven to disagree
/// on a real, masked comparison, and `registry::multi_vector::tests` for where each entry's own value is proven
/// to differ from the others'.
///
/// Carries no `query_mask`/`document_mask`, unlike `late_interaction_score` itself: every real embedding this
/// crate's own catalog produces (`embed::multi_vector::MultiVectorTextEmbedding::embed`/`embed_query`) already
/// carries only its real rows, so a caller scoring real catalog output has no mask to supply — narrowed rather
/// than left to advertise a parameter nothing in this crate constructs
/// (`.superpowers/sdd/phase-4a-review.md`, "known and deferred" #4). `late_interaction_score` keeps both: it
/// remains the general, reference-faithful primitive for any caller who pads and stacks their own batch through
/// the fully public `MultiVectorEmbedding::from_rows`, independent of whether this crate's own pipeline needs one
/// today.
///
/// The empty-document sentinel is never rescaled: `late_interaction_score` returns exactly `EMPTY_DOCUMENT_SCORE`
/// (a fixed constant, not a computed value that could coincidentally equal it — the only way a real comparison
/// reaches that exact value is through the same early return, since a document with at least one real row always
/// contributes at least one genuine dot-product sum instead) when the document has no real rows, and dividing
/// that sentinel by a query's own row count would still sort a document with nothing to compare against ahead of
/// one with real, if poor, matches once the sentinel's magnitude shrank enough — the property
/// `EMPTY_DOCUMENT_SCORE` exists to guarantee is left alone rather than reopened by a reduction meant for real
/// sums.
pub fn late_interaction_score_for(
  reduction: ScoreReduction,
  query: &MultiVectorEmbedding,
  document: &MultiVectorEmbedding,
  masked_document_row_fill: MaskedRowFill,
) -> f32 {
  let sum = late_interaction_score(query, None, document, None, masked_document_row_fill);
  if sum == EMPTY_DOCUMENT_SCORE {
    return sum;
  }
  reduction.apply(sum, query.row_count())
}

#[cfg(test)]
mod tests;
