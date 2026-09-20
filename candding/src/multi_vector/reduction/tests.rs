use super::*;

/// A query of 3 rows against a document of 2, chosen so the raw MaxSim sum is not a round number: this is the
/// pair every test below reuses so each one is checking one property of the reduction, not re-deriving the sum.
fn query_and_document() -> (MultiVectorEmbedding, MultiVectorEmbedding) {
  let query = MultiVectorEmbedding::from_rows(2, [vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]]);
  let document = MultiVectorEmbedding::from_rows(2, [vec![1.0, 0.0], vec![0.5, 0.5]]);
  (query, document)
}

/// `Sum` never scales: the reduced score equals the bare `late_interaction_score` it wraps, for the same pair.
#[test]
fn sum_returns_the_raw_maxsim_sum_unchanged() {
  let (query, document) = query_and_document();
  let raw = late_interaction_score(&query, None, &document, None);
  let reduced = late_interaction_score_for(ScoreReduction::Sum, &query, None, &document, None);
  assert_eq!(reduced, raw);
}

/// `MeanByQueryLength` divides by the query's real row count — 3 here, with no padding.
#[test]
fn mean_by_query_length_divides_by_the_real_row_count() {
  let (query, document) = query_and_document();
  let raw = late_interaction_score(&query, None, &document, None);
  let reduced = late_interaction_score_for(
    ScoreReduction::MeanByQueryLength,
    &query,
    None,
    &document,
    None,
  );
  assert!(
    (reduced - raw / 3.0).abs() < 1e-6,
    "{reduced} vs {}",
    raw / 3.0
  );
}

/// The single test this milestone's own task exists to demand: two reductions applied to the identical pair must
/// disagree, and both disagreements must match their own formula exactly. An implementation that hardcoded either
/// behaviour regardless of `reduction` — always the plain sum, or always the mean — would pass exactly one of
/// these two assertions and fail the other; an implementation that ignored `reduction` in some other way (a copy-
/// paste that always ran `Sum`'s own arm, say) fails here rather than silently reporting bge-m3's own score as
/// though it followed the ColBERT convention seven parts from now.
#[test]
fn sum_and_mean_by_query_length_disagree_on_the_same_pair() {
  let (query, document) = query_and_document();
  let sum = late_interaction_score_for(ScoreReduction::Sum, &query, None, &document, None);
  let mean = late_interaction_score_for(
    ScoreReduction::MeanByQueryLength,
    &query,
    None,
    &document,
    None,
  );
  assert_ne!(
    sum, mean,
    "a 3-row query must not divide out to its own sum"
  );
  assert!((sum - mean * 3.0).abs() < 1e-5, "{sum} vs {}", mean * 3.0);
}

/// A padded query row must not count toward the divisor: three rows with the last marked padding divides by 2,
/// not 3, matching `late_interaction_score`'s own contract that a padding row contributes nothing to the sum
/// either — the two properties have to agree, since dividing a sum that excludes a row by a count that includes
/// it would still be answering a different question from the reference's own `q_reps.size(0)`, which counts only
/// the query embedding it actually built (a real query is never padded to begin with; this proves the divisor
/// tracks the mask if one is ever present rather than the embedding's raw `row_count()`).
#[test]
fn padding_is_excluded_from_the_divisor_the_same_way_it_is_excluded_from_the_sum() {
  let (query, document) = query_and_document();
  let mask = [true, true, false];
  let raw = late_interaction_score(&query, Some(&mask), &document, None);
  let reduced = late_interaction_score_for(
    ScoreReduction::MeanByQueryLength,
    &query,
    Some(&mask),
    &document,
    None,
  );
  assert!(
    (reduced - raw / 2.0).abs() < 1e-6,
    "{reduced} vs {}",
    raw / 2.0
  );
}

/// An empty query (zero real rows) sums to `0.0` by `late_interaction_score`'s own contract; `MeanByQueryLength`
/// must leave that `0.0` alone rather than dividing it by its own zero divisor into a `NaN`.
#[test]
fn mean_by_query_length_on_an_empty_query_stays_zero_not_nan() {
  let empty_query = MultiVectorEmbedding::from_rows(2, Vec::<Vec<f32>>::new());
  let document = MultiVectorEmbedding::from_rows(2, [vec![1.0, 0.0]]);
  let reduced = late_interaction_score_for(
    ScoreReduction::MeanByQueryLength,
    &empty_query,
    None,
    &document,
    None,
  );
  assert_eq!(reduced, 0.0);
  assert!(!reduced.is_nan());
}

/// Neither reduction rescales the empty-document sentinel: `f32::MIN` divided by any positive query length is
/// still an enormous negative number in principle, but this function special-cases the sentinel so it comes back
/// bit-for-bit unchanged rather than merely "still very negative."
#[test]
fn neither_reduction_touches_the_empty_document_sentinel() {
  let query = MultiVectorEmbedding::from_rows(2, [vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]]);
  let empty_document = MultiVectorEmbedding::from_rows(2, Vec::<Vec<f32>>::new());
  for reduction in [ScoreReduction::Sum, ScoreReduction::MeanByQueryLength] {
    let reduced = late_interaction_score_for(reduction, &query, None, &empty_document, None);
    assert_eq!(reduced, f32::MIN, "{reduction:?}");
  }
}

#[test]
fn score_reduction_serializes_snake_case() {
  assert_eq!(
    serde_json::to_string(&ScoreReduction::MeanByQueryLength).unwrap(),
    "\"mean_by_query_length\""
  );
  assert_eq!(
    serde_json::from_str::<ScoreReduction>("\"sum\"").unwrap(),
    ScoreReduction::Sum
  );
}
