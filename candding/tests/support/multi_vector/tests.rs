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
