//! `assert_multi_vector_row`'s three cases, mirroring `sparse::tests`' own three for `assert_sparse_row`: a row
//! named in `expected_row_count_divergence` is checked against the recorded counts rather than against each
//! other, a resolved one fails loudly as stale, and a row the list does not name still compares normally.

use super::*;

fn embedding(rows: &[[f32; 2]]) -> MultiVectorEmbedding {
  MultiVectorEmbedding::from_rows(2, rows.iter().map(|r| r.to_vec()))
}

fn meta_with(divergence: Vec<ExpectedRowCountDivergence>) -> MultiVectorMeta {
  MultiVectorMeta {
    model_id: "test/model".to_string(),
    head: "test_head".to_string(),
    dim: 2,
    max_length: 10,
    n_inputs: 1,
    dtype: "float32".to_string(),
    keeps_cls_row: false,
    projection_in: 2,
    projection_out: 2,
    projection_bias: true,
    normalize: true,
    score_reduction: "sum".to_string(),
    empty_tokens: None,
    long_tokens: None,
    expected_row_count_divergence: divergence,
  }
}

fn divergence(row: usize) -> ExpectedRowCountDivergence {
  ExpectedRowCountDivergence {
    row,
    name: "whitespace".to_string(),
    candding_rows: 2,
    reference_rows: 1,
  }
}

#[test]
fn identical_rows_pass_the_tightest_column() {
  let a = embedding(&[[1.0, 0.0], [0.0, 1.0]]);
  let b = embedding(&[[1.0, 0.0], [0.0, 1.0]]);
  assert_multi_vector_row(
    "identical",
    0,
    &a,
    &b,
    &MultiVectorTolerance::F32_CPU,
    &meta_with(vec![]),
  );
}

/// A row named in `expected_row_count_divergence` is checked against the recorded counts, not each other: a
/// 2-row embedding against a 1-row one, which a plain row-count comparison would otherwise reject outright,
/// passes here because the row is named with exactly these counts.
#[test]
fn a_row_named_in_the_divergence_list_is_checked_against_the_recorded_counts_not_each_other() {
  let actual = embedding(&[[1.0, 0.0], [0.0, 1.0]]);
  let expected = embedding(&[[1.0, 0.0]]);
  assert_multi_vector_row(
    "row0",
    0,
    &actual,
    &expected,
    &MultiVectorTolerance::F32_CPU,
    &meta_with(vec![divergence(0)]),
  );
}

/// If candding stops disagreeing with the reference on this row — simulated here by giving both sides the same
/// one-row shape the annotation says they should *not* share — the recorded counts no longer match and the
/// assertion fails, naming itself as stale.
#[test]
#[should_panic(expected = "the recorded divergence is stale")]
fn a_resolved_divergence_fails_loudly_as_stale() {
  let actual = embedding(&[[1.0, 0.0]]);
  let expected = embedding(&[[1.0, 0.0]]);
  assert_multi_vector_row(
    "row0",
    0,
    &actual,
    &expected,
    &MultiVectorTolerance::F32_CPU,
    &meta_with(vec![divergence(0)]),
  );
}

/// A row `expected_row_count_divergence` does not name compares normally: a genuine row-count mismatch is still
/// rejected, proving this function does not quietly wave every disagreement through.
#[test]
#[should_panic(expected = "row count")]
fn a_row_not_named_in_the_divergence_list_compares_normally() {
  let actual = embedding(&[[1.0, 0.0], [0.0, 1.0]]);
  let expected = embedding(&[[1.0, 0.0]]);
  assert_multi_vector_row(
    "row0",
    0,
    &actual,
    &expected,
    &MultiVectorTolerance::F32_CPU,
    &meta_with(vec![divergence(1)]),
  );
}

/// A row not in the divergence list, with matching row counts, still runs a real content comparison —
/// `identical_rows_pass_the_tightest_column`'s negative control: two very different unit vectors fail cosine.
#[test]
#[should_panic(expected = "cosine")]
fn a_row_not_in_the_divergence_list_still_checks_content() {
  let actual = embedding(&[[1.0, 0.0]]);
  let expected = embedding(&[[0.0, 1.0]]);
  assert_multi_vector_row(
    "row0",
    0,
    &actual,
    &expected,
    &MultiVectorTolerance::F32_CPU,
    &meta_with(vec![]),
  );
}
