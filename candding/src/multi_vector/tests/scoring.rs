//! `late_interaction_score`'s own tests: the formula by hand, its asymmetry, that padding on either side cannot
//! win by construction, and the defined answers for both empty shapes.

use super::*;

/// `Σᵢ maxⱼ (queryᵢ · documentⱼ)`, computed by hand: query row `[1,0]` dots to `{1, 0, 1}` against the three
/// document rows and maxes at `1`; query row `[0,1]` dots to `{0, 1, 1}` and also maxes at `1`. The two rows sum
/// to `2.0`.
#[test]
fn hand_computed_score_matches_the_maxsim_formula() {
  let query = MultiVectorEmbedding::from_rows(2, [vec![1.0, 0.0], vec![0.0, 1.0]]);
  let document =
    MultiVectorEmbedding::from_rows(2, [vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]]);
  assert_eq!(
    late_interaction_score(&query, None, &document, None, MaskedRowFill::DtypeMinimum),
    2.0
  );
}

/// The same two matrices, reduced the other way around: each of the three rows now playing the query role dots
/// to `{1, 0}`, `{0, 1}` or `{1, 1}` against the two rows now playing the document role, every one maxing at
/// `1`, summed over three rows to `3.0` — not merely a different number from `2.0` but a different formula,
/// since it also sums three terms instead of two.
#[test]
fn swapping_query_and_document_changes_the_score() {
  let a = MultiVectorEmbedding::from_rows(2, [vec![1.0, 0.0], vec![0.0, 1.0]]);
  let b = MultiVectorEmbedding::from_rows(2, [vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]]);
  assert_eq!(
    late_interaction_score(&a, None, &b, None, MaskedRowFill::DtypeMinimum),
    2.0
  );
  assert_eq!(
    late_interaction_score(&b, None, &a, None, MaskedRowFill::DtypeMinimum),
    3.0
  );
}

/// A document-side padding row (`[100, 0]`, engineered to dot to `100` against the query and dominate any
/// unmasked maximum) is excluded from the maximum entirely: masked `false`, the score is the `0.5` the two real
/// rows alone produce (`max(0.0, 0.5) = 0.5`, summed over the query's one row); left unmasked, the same matrix
/// scores `100.0`, proving the padding row really would win if it were counted.
#[test]
fn document_side_padding_never_wins_a_maximum() {
  let query = MultiVectorEmbedding::from_rows(2, [vec![1.0, 0.0]]);
  let document =
    MultiVectorEmbedding::from_rows(2, [vec![0.0, 1.0], vec![0.5, 0.0], vec![100.0, 0.0]]);
  let masked = late_interaction_score(
    &query,
    None,
    &document,
    Some(&[true, true, false]),
    MaskedRowFill::DtypeMinimum,
  );
  assert_eq!(masked, 0.5);
  let unmasked = late_interaction_score(&query, None, &document, None, MaskedRowFill::DtypeMinimum);
  assert_eq!(
    unmasked, 100.0,
    "the padding row would dominate the maximum if it were not excluded"
  );
}

/// The two `MaskedRowFill` conventions genuinely disagree, not just in magnitude: with every real document row
/// scoring negative against the query, a masked row filled with `Zero` beats them (`0.0` is the largest
/// candidate), where the identical masked row filled with `DtypeMinimum` never can. An implementation that
/// hardcoded either fill regardless of the parameter — the crate-wide constant this milestone's own review
/// flagged as a named limitation rather than a closed one — would pass exactly one of these two assertions and
/// fail the other.
#[test]
fn dtype_minimum_and_zero_fill_disagree_when_every_real_row_scores_negative() {
  let query = MultiVectorEmbedding::from_rows(2, [vec![1.0, 0.0]]);
  let document = MultiVectorEmbedding::from_rows(2, [vec![-1.0, 0.0], vec![10.0, 10.0]]);
  let mask = [true, false];
  let dtype_min = late_interaction_score(
    &query,
    None,
    &document,
    Some(&mask),
    MaskedRowFill::DtypeMinimum,
  );
  let zero = late_interaction_score(&query, None, &document, Some(&mask), MaskedRowFill::Zero);
  assert_eq!(
    dtype_min, -1.0,
    "the real, negative row must still win over a dtype-minimum-filled masked row"
  );
  assert_eq!(
    zero, 0.0,
    "the masked row, filled with zero, beats the real negative row"
  );
  assert_ne!(dtype_min, zero);
}

/// A query-side padding row (`[1,1]`, which would itself contribute its own `max` of `1.0` against the document
/// below) is excluded from the sum entirely: masked `false`, the score is the `2.0` the two real query rows
/// alone produce; left unmasked, the same matrix scores `3.0`, proving the padding row really would add its own
/// term if it were counted.
#[test]
fn query_side_padding_contributes_nothing_to_the_sum() {
  let query = MultiVectorEmbedding::from_rows(2, [vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]]);
  let document = MultiVectorEmbedding::from_rows(2, [vec![1.0, 0.0], vec![0.0, 1.0]]);
  let masked = late_interaction_score(
    &query,
    Some(&[true, true, false]),
    &document,
    None,
    MaskedRowFill::DtypeMinimum,
  );
  assert_eq!(masked, 2.0);
  let unmasked = late_interaction_score(&query, None, &document, None, MaskedRowFill::DtypeMinimum);
  assert_eq!(
    unmasked, 3.0,
    "the padding row would add its own maximum to the sum if it were not excluded"
  );
}

/// Two structurally empty matrices, declared with different widths on purpose: the document side's own
/// emptiness is checked before either side's `dim()` is ever read, so this is a defined `EMPTY_DOCUMENT_SCORE`
/// rather than a dim-mismatch panic. `-1e9`, not this dtype's own minimum: pinned to the literal value
/// `sentence-transformers`'s own `_EMPTY_DOCUMENT_SCORE` uses (`EMPTY_DOCUMENT_SCORE`'s own doc), which is what
/// `scripts/gen_reference.py`'s `colbert_score`/`colbert_score_sum` now return for the identical shape — a test
/// against merely "very negative" would still pass if this drifted back to this dtype's own minimum or to
/// `gen_reference.py`'s own former `0.0`, disagreeing with the reference either way without failing here.
#[test]
fn two_empty_matrices_score_the_empty_document_sentinel_even_with_mismatched_dims() {
  let query = MultiVectorEmbedding::from_rows(3, Vec::<Vec<f32>>::new());
  let document = MultiVectorEmbedding::from_rows(7, Vec::<Vec<f32>>::new());
  assert_eq!(
    late_interaction_score(&query, None, &document, None, MaskedRowFill::DtypeMinimum),
    -1e9
  );
}

/// A sum with nothing in it: no real query row exists to contribute a term, so the total is `0.0` regardless of
/// what the document contains.
#[test]
fn an_empty_query_against_a_real_document_sums_to_zero() {
  let query = MultiVectorEmbedding::from_rows(2, Vec::<Vec<f32>>::new());
  let document = MultiVectorEmbedding::from_rows(2, [vec![1.0, 1.0]]);
  assert_eq!(
    late_interaction_score(&query, None, &document, None, MaskedRowFill::DtypeMinimum),
    0.0
  );
}

/// A document with no real rows scores the sentinel regardless of the query — the same answer the two-empty
/// case gives, since the document side decides first.
#[test]
fn a_real_query_against_an_empty_document_scores_the_empty_document_sentinel() {
  let query = MultiVectorEmbedding::from_rows(2, [vec![1.0, 0.0]]);
  let document = MultiVectorEmbedding::from_rows(2, Vec::<Vec<f32>>::new());
  assert_eq!(
    late_interaction_score(&query, None, &document, None, MaskedRowFill::DtypeMinimum),
    -1e9
  );
}

/// A mask whose length disagrees with its own embedding's row count is a caller bug this function refuses
/// rather than reading past the shorter of the two or silently ignoring the extra length.
#[test]
#[should_panic(expected = "query mask length must match its row count")]
fn a_mismatched_query_mask_length_panics() {
  let query = MultiVectorEmbedding::from_rows(2, [vec![1.0, 0.0]]);
  let document = MultiVectorEmbedding::from_rows(2, [vec![1.0, 0.0]]);
  late_interaction_score(
    &query,
    Some(&[true, true]),
    &document,
    None,
    MaskedRowFill::DtypeMinimum,
  );
}

/// Two embeddings from different checkpoints (different projected widths) have nothing meaningful to compare;
/// this refuses rather than truncating to the shorter width through `zip` and returning a number that looks
/// like a real score.
#[test]
#[should_panic(expected = "late interaction compares rows of equal width")]
fn comparing_different_dims_panics_when_there_is_something_real_to_compare() {
  let query = MultiVectorEmbedding::from_rows(2, [vec![1.0, 0.0]]);
  let document = MultiVectorEmbedding::from_rows(3, [vec![1.0, 0.0, 0.0]]);
  late_interaction_score(&query, None, &document, None, MaskedRowFill::DtypeMinimum);
}
