//! `MultiVectorEmbedding`'s own small operations; `late_interaction_score`'s own tests live in `scoring`.

use super::*;

/// `dim()` is a property of the head, not of any one call's surviving-token count: an embedding built with zero
/// rows still reports the width its non-empty siblings would, rather than losing it the way inferring `dim`
/// from a (missing) first row would.
#[test]
fn an_empty_embedding_still_reports_its_declared_width() {
  let embedding = MultiVectorEmbedding::from_rows(5, Vec::<Vec<f32>>::new());
  assert_eq!(embedding.dim(), 5);
  assert_eq!(embedding.row_count(), 0);
  assert!(embedding.is_empty());
  assert_eq!(embedding.rows().count(), 0);
}

/// Rows come back in the order they were given, each with its own `dim` components — the flat storage
/// `MultiVectorEmbedding`'s own doc justifies is not observable as anything other than an ordinary row-major
/// matrix from the outside.
#[test]
fn rows_come_back_in_construction_order() {
  let embedding = MultiVectorEmbedding::from_rows(2, [vec![1.0, 2.0], vec![3.0, 4.0]]);
  assert_eq!(embedding.row_count(), 2);
  assert!(!embedding.is_empty());
  let rows: Vec<Vec<f32>> = embedding.rows().map(<[f32]>::to_vec).collect();
  assert_eq!(rows, vec![vec![1.0, 2.0], vec![3.0, 4.0]]);
}

/// `from_rows`' own width contract: every row must carry exactly `dim` components, or the flat buffer's
/// `row_count()` arithmetic would silently lie about how many whole rows it actually holds.
#[test]
#[should_panic(expected = "has 3 components, expected 2")]
fn from_rows_panics_on_a_row_of_the_wrong_width() {
  MultiVectorEmbedding::from_rows(2, [vec![1.0, 2.0, 3.0]]);
}

/// A declared-zero-width embedding is a degenerate shape `from_rows` does not refuse (no row could ever satisfy
/// `dim == 0` except an empty one), and `rows()`'s own `chunks(dim.max(1))` substitution exists precisely so
/// this does not panic on `chunks(0)`.
#[test]
fn a_zero_width_embedding_iterates_zero_rows_without_panicking() {
  let embedding = MultiVectorEmbedding::from_rows(0, Vec::<Vec<f32>>::new());
  assert_eq!(embedding.dim(), 0);
  assert_eq!(embedding.rows().count(), 0);
}

mod scoring;
