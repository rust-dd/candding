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

/// `late_interaction_score` with no masks, since catalog output holds only real rows, then the checkpoint's own
/// `reduction`; the empty-document sentinel is returned unscaled, so that document still sorts last.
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
