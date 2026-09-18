//! `assert_sparse_close`'s own four cases, plus `assert_sparse_row`'s three: a divergence named in
//! `expected_divergence` is checked against its recorded counts rather than against each other, a resolved one
//! fails loudly as stale, and a row the list does not name still compares normally.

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

/// `{1,2}` against `{1}`: intersection `{1}`, union `{1,2}` → Jaccard 1/2. Index 2's own tiny weight leaves
/// the cosine and the max-abs both comfortably inside even the loosest column, so only Jaccard can fail this
/// floor — a version that compared only the shared index would report Jaccard 1/1 = 1.0 and this floor would
/// never fire.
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

/// The pair `assert_sparse_close` alone would reject outright ("one side is empty") passes here, because the
/// row is named in `expected_divergence` with exactly these counts recorded.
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

/// If candding stops disagreeing with the reference on this row — here, simulated by giving it the empty
/// vector the annotation says it should *not* have — the recorded counts no longer match and the assertion
/// fails, naming itself as stale rather than silently accepting whatever the row now says.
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

/// A row `expected_divergence` does not name compares normally: the same "one side is empty" pair
/// `assert_sparse_close` rejects on its own is still rejected here, proving `assert_sparse_row` does not
/// quietly wave every mismatch through.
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

/// Every registered sparse fixture's own `sparse_meta.json` against the registry entry for the same id — no
/// model loaded, no reference recomputed, just the two already-committed sources of truth read and compared.
/// This is the check that would have caught `naver/splade-code-06B`'s fixture writing `"splade_tied_lm"` against
/// the registry's `"splade_tied"` the moment either one was written, rather than leaving it for a reader to spot
/// by eye. Driven by `registry::sparse::all()` rather than a hand-kept id list, so a new `Encoded` entry is
/// covered the moment it is registered instead of only once someone remembers to add its id here — a hardcoded
/// list of three silently missed both `minicoil` and `bm42` for a full milestone each. `Computed` entries
/// (`Qdrant/bm25` today) are skipped: they carry no fixture directory at all, by design, so there is no
/// `sparse_meta.json` for this check to read.
#[test]
fn every_registered_fixture_s_head_matches_its_registry_entry() {
  for descriptor in candding::registry::sparse::all() {
    if descriptor.computation != candding::registry::sparse::SparseComputation::Encoded {
      continue;
    }
    load_sparse_reference(&descriptor.id);
  }
}
