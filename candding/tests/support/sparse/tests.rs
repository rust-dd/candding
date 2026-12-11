use super::*;

fn se(pairs: &[(u32, f32)]) -> SparseEmbedding {
  SparseEmbedding::from_pairs(pairs.iter().copied())
}

#[test]
fn identical_vectors_pass_the_tightest_column() {
  let a = se(&[(1, 0.5), (7, 1.5), (9, 0.25)]);
  let b = se(&[(1, 0.5), (7, 1.5), (9, 0.25)]);
  assert_sparse_close("identical", &a, &b, &SparseTolerance::F32_CPU);
}

/// Only Jaccard can fail here: index 2's tiny weight keeps cosine and max-abs inside every column.
#[test]
#[should_panic(expected = "jaccard 0.5000")]
fn one_missing_index_is_measured_over_the_union_not_the_intersection() {
  let a = se(&[(1, 1.0), (2, 0.001)]);
  let b = se(&[(1, 1.0)]);
  let tol = SparseTolerance {
    jaccard: 0.7,
    ..SparseTolerance::BF16_CPU
  };
  assert_sparse_close("one missing", &a, &b, &tol);
}

#[test]
fn two_empty_vectors_pass_without_dividing_by_a_zero_norm() {
  let empty = se(&[]);
  assert_sparse_close("both empty", &empty, &se(&[]), &SparseTolerance::F32_CPU);
}

#[test]
#[should_panic(expected = "actual 0 nnz, expected 1 nnz")]
fn one_empty_against_one_non_empty_fails_naming_both_counts() {
  let empty = se(&[]);
  let full = se(&[(3, 1.0)]);
  assert_sparse_close("mismatch", &empty, &full, &SparseTolerance::F32_CPU);
}

fn meta_with(divergence: Vec<ExpectedDivergence>) -> SparseMeta {
  SparseMeta {
    revision: "main".into(),
    model_id: "test/model".to_string(),
    head: "test_head".to_string(),
    vocab_size: 10,
    max_length: 10,
    n_inputs: 1,
    dtype: "float32".to_string(),
    empty_tokens: None,
    long_tokens: None,
    expected_divergence: divergence,
  }
}

fn divergence(row: usize) -> ExpectedDivergence {
  ExpectedDivergence {
    row,
    name: "whitespace".to_string(),
    candding_nnz: 1,
    reference_nnz: 0,
  }
}

#[test]
fn a_row_named_in_expected_divergence_is_checked_against_the_recorded_counts_not_each_other() {
  let actual = se(&[(6, 0.0273)]);
  let expected = se(&[]);
  let meta = meta_with(vec![divergence(0)]);
  assert_sparse_row(
    "row0",
    0,
    &actual,
    &expected,
    &SparseTolerance::F32_CPU,
    &meta,
  );
}

#[test]
#[should_panic(expected = "the recorded divergence is stale")]
fn a_resolved_divergence_fails_loudly_as_stale() {
  let actual = se(&[]);
  let expected = se(&[]);
  let meta = meta_with(vec![divergence(0)]);
  assert_sparse_row(
    "row0",
    0,
    &actual,
    &expected,
    &SparseTolerance::F32_CPU,
    &meta,
  );
}

#[test]
#[should_panic(expected = "one side is empty")]
fn a_row_not_named_in_expected_divergence_compares_normally() {
  let actual = se(&[(3, 1.0)]);
  let expected = se(&[]);
  let meta = meta_with(vec![divergence(1)]);
  assert_sparse_row(
    "row0",
    0,
    &actual,
    &expected,
    &SparseTolerance::F32_CPU,
    &meta,
  );
}

#[test]
fn every_registered_fixture_s_head_matches_its_registry_entry() {
  for descriptor in candding::registry::sparse::all() {
    if descriptor.computation != candding::registry::sparse::SparseComputation::Encoded {
      continue;
    }
    load_sparse_reference(&descriptor.id);
  }
}
