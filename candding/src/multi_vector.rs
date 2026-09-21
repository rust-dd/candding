//! The multi-vector embedding output: one row per surviving token, each a vector of the checkpoint's projected
//! width, disjoint from `Encoder`'s dense `(batch, seq, hidden)` tensor and from `SparseEmbedding`'s index/value
//! pairs. `BAAI/bge-m3`'s own third head, `colbert-ir/colbertv2.0`, `answerdotai/answerai-colbert-small-v1` and
//! `jinaai/jina-colbert-v2` all produce this shape; see `.superpowers/sdd/phase-4-facts.md` for what was measured
//! about each one.

/// A matrix of row vectors, stored as one flat, row-major buffer rather than `Vec<Vec<f32>>`.
/// `late_interaction_score` compares every row of one embedding against every row of another — an
/// O(rows × rows × dim) sweep that reads every component of both matrices at least once — so a single
/// contiguous allocation, the layout candle's own tensors already use, is read in order rather than chasing one
/// heap allocation per row across memory. `dim` is carried independently of `row_count()`: a checkpoint's
/// projected width is a property of its head, not of any one input's surviving-token count, so a document with
/// zero surviving tokens still reports the same width its non-empty siblings do rather than losing it to an
/// empty `Vec`'s own missing first row.
///
/// Distinct from `SparseEmbedding` (a sparse row over a shared index space, one per input) and from whatever
/// `Encoder::forward` returns (one dense hidden-state tensor per *batch*, pooling left to the caller): a
/// multi-vector embedding is already pooled to "one row per surviving token" by its own head, the same way a
/// `SparseEmbedding` already is by its own, and it is genuinely a matrix rather than a vector — folding it into
/// either existing type would either lose the per-token rows or misdescribe them as a sparse index space they
/// are not.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiVectorEmbedding {
  data: Vec<f32>,
  dim: usize,
}

impl MultiVectorEmbedding {
  /// Builds an embedding from its rows, each of exactly `dim` components. `dim` is explicit rather than
  /// inferred from the first row so an empty embedding (zero rows — a real, measured shape: `BAAI/bge-m3`'s own
  /// head still returns one real vector for a fixture that tokenizes to nothing, and a document entirely
  /// removed by a punctuation skiplist would return none at all) still carries the width its head actually
  /// projects to, not zero.
  ///
  /// # Panics
  ///
  /// If any row's length is not `dim`. Every real source of rows (a head's own projection, this crate's own
  /// tests) produces same-width rows by construction; a mismatch here is a caller bug this type refuses to
  /// store silently rather than a shape `row_count()` could still report a number for.
  pub fn from_rows(dim: usize, rows: impl IntoIterator<Item = Vec<f32>>) -> Self {
    let mut data = Vec::new();
    for (index, row) in rows.into_iter().enumerate() {
      assert_eq!(
        row.len(),
        dim,
        "multi-vector row {index} has {} components, expected {dim}",
        row.len()
      );
      data.extend(row);
    }
    Self { data, dim }
  }

  /// The width every row carries, independent of how many rows there are — see the type's own doc.
  pub fn dim(&self) -> usize {
    self.dim
  }

  /// How many rows this embedding carries — the fact `SparseEmbedding` has no counterpart of, since a sparse
  /// row is already one fixed-shape value and a dense pooled vector never varies at all.
  pub fn row_count(&self) -> usize {
    self.data.len().checked_div(self.dim).unwrap_or(0)
  }

  pub fn is_empty(&self) -> bool {
    self.row_count() == 0
  }

  /// Rows in order. `chunks` is handed `dim.max(1)` rather than `dim` so a (real-world impossible, but not
  /// refused by `from_rows`) zero-width embedding iterates zero times rather than panicking on `chunks(0)`;
  /// `data` is always empty in that case too, since no nonzero-length row could ever have been stored against a
  /// `dim` of zero, so the substitution changes nothing a real caller could observe.
  pub fn rows(&self) -> impl Iterator<Item = &[f32]> {
    self.data.chunks(self.dim.max(1))
  }
}

/// The score an embedding with no real rows contributes as a document, regardless of the query: negative enough
/// that it always sorts behind a real document rather than propagating whatever summing
/// `EXCLUDED_DOCUMENT_ROW` once per query row would otherwise produce — a number that would depend on the
/// query's own real row count rather than only on the document being empty, which is exactly what the facts
/// file's own reference explicitly overrides rather than leaves to fall out of the general reduction
/// (`.superpowers/sdd/phase-4-facts.md`, "Empty-document handling"). Two empty matrices scored against each
/// other take this same path: a document with nothing to compare against contributes nothing regardless of
/// what the query looks like, so its own emptiness is checked first, ahead of the query's.
const EMPTY_DOCUMENT_SCORE: f32 = f32::MIN;

/// The value a masked-out document row's dot product is replaced with before the per-query-row maximum, so it
/// can never win that maximum regardless of how negative a real dot product is. `f32::MIN` is this crate's own
/// dtype's minimum, the same `torch.finfo(dtype).min` convention `sentence-transformers`' own reference uses
/// (`.superpowers/sdd/phase-4-facts.md` §1.4) — the library serving both Stanford-ColBERT-style checkpoints —
/// cited there as "the more correct" choice over filling with zero, which a real (not merely padded) negative
/// similarity could then lose to.
///
/// **Known limitation**: `FlagEmbedding` — `BAAI/bge-m3`'s own reference, §5.3 — fills the identical position
/// with zero instead, not the dtype minimum, and the facts file names this directly as a disagreement between
/// the two reference libraries in this exact space, not a case where one is simply wrong. This is the same
/// *kind* of per-checkpoint divergence the milestone resolved as real registry data for `keeps_cls_row` and
/// `score_reduction`; here it is one constant, crate-wide, following only the `sentence-transformers` side, with
/// no `MultiVectorEntry` field a checkpoint could set to pick the other. Consequence: unreachable in production
/// today, since `query_mask`/`document_mask` are threaded through and tested (this module's own tests) but every
/// real call site passes `None` (`late_interaction_score_for`'s own doc) — the first checkpoint whose real caller
/// supplies a document mask, scored against a reference that itself follows the zero-fill convention, would
/// disagree with that reference for this reason rather than a numeric one, and nothing here would name it.
const EXCLUDED_DOCUMENT_ROW: f32 = f32::MIN;

/// Late interaction (MaxSim): for every real row of `query`, the largest dot product against any real row of
/// `document`, summed over query rows. **Asymmetric by construction**, not by omission: `document`'s rows are
/// reduced by maximum before `query`'s are reduced by sum, so `late_interaction_score(a, .., b, ..)` and
/// `late_interaction_score(b, .., a, ..)` read different formulas, not just different arguments to the same
/// one — see this module's own tests for a pair where swapping them changes the answer. This is the reduction
/// `.superpowers/sdd/phase-4-facts.md` (§1.4, transcribed from the installed `sentence-transformers` reference)
/// names for every checkpoint this milestone covers, not a symmetric approximation of it.
///
/// `query_mask`/`document_mask` mark which rows are real (`true`) versus padding (`false`); `None` means every
/// row is real, the shape every checkpoint in this milestone actually produces today, since its own head never
/// hands back a row it does not mean — the design document's own punctuation skiplist drops a row by a masked
/// *gather* before this function ever sees it, not by handing this function a row to then ignore. The two sides
/// are still treated asymmetrically when a mask is given, matching the reference exactly: a padding row on the
/// document side is excluded from ever winning a maximum (filled with `EXCLUDED_DOCUMENT_ROW` before the
/// per-query-row `max`); a padding row on the query side is excluded from the sum entirely, equivalent to the
/// reference's own "compute the maximum, then multiply it by zero" for the same reason a term multiplied by
/// zero need not be computed at all. A mask exists here, ahead of any real caller needing one today, because
/// "padding on either side must not contribute" is this function's own contract, not only a property its future
/// callers happen to uphold by never producing padding in the first place — see this module's own tests for a
/// matrix built with rows engineered to change the answer if they were ever counted.
///
/// Two empty matrices score `EMPTY_DOCUMENT_SCORE` (the document side decides first); an empty query against a
/// real document scores `0.0` (a sum with nothing in it); a real query against an empty document scores
/// `EMPTY_DOCUMENT_SCORE` regardless of the query. Neither shape ever panics.
///
/// # Panics
///
/// If a mask's length does not match its own embedding's `row_count()`, or if `query` and `document` carry
/// different `dim()`s while both have at least one real row to compare — a caller comparing two checkpoints'
/// output directly against each other has already made a mistake no finite score should paper over.
pub fn late_interaction_score(
  query: &MultiVectorEmbedding,
  query_mask: Option<&[bool]>,
  document: &MultiVectorEmbedding,
  document_mask: Option<&[bool]>,
) -> f32 {
  if let Some(mask) = query_mask {
    assert_eq!(
      mask.len(),
      query.row_count(),
      "query mask length must match its row count"
    );
  }
  if let Some(mask) = document_mask {
    assert_eq!(
      mask.len(),
      document.row_count(),
      "document mask length must match its row count"
    );
  }

  let document_is_real = |index: usize| document_mask.is_none_or(|mask| mask[index]);
  if !(0..document.row_count()).any(document_is_real) {
    return EMPTY_DOCUMENT_SCORE;
  }

  let query_is_real = |index: usize| query_mask.is_none_or(|mask| mask[index]);
  query
    .rows()
    .enumerate()
    .filter(|(index, _)| query_is_real(*index))
    .map(|(_, query_row)| {
      document
        .rows()
        .enumerate()
        .map(|(index, document_row)| {
          if document_is_real(index) {
            dot(query_row, document_row)
          } else {
            EXCLUDED_DOCUMENT_ROW
          }
        })
        .fold(f32::MIN, f32::max)
    })
    .sum()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
  assert_eq!(
    a.len(),
    b.len(),
    "late interaction compares rows of equal width; got {} and {}",
    a.len(),
    b.len()
  );
  a.iter().zip(b).map(|(x, y)| x * y).sum()
}

mod reduction;

pub use reduction::ScoreReduction;
pub use reduction::late_interaction_score_for;

#[cfg(test)]
mod tests;
