//! Which matrix the synthetic reranker's two rows come from, through `build`: the tie the descriptor states, checked
//! against the checkpoint's `tie_word_embeddings` and the weights it carries.

use super::*;

/// A tied checkpoint scores through its embedding rows, an untied one through `lm_head`: a copy of the embedding
/// scores exactly as the tied checkpoint does, a different matrix does not, a checkpoint that contradicts its own
/// `tie_word_embeddings` is refused either way, and so is a descriptor whose unembedding contradicts the checkpoint.
#[test]
fn the_tie_decides_which_matrix_the_two_rows_come_from() {
  let tied = scores(
    &build(&checkpoint(true, LmHead::Absent), identity()).unwrap(),
    8,
  );
  let copy = build(
    &checkpoint(false, LmHead::SameAsEmbedding),
    identity_untied(),
  )
  .unwrap();
  assert_eq!(scores(&copy, 8), tied);
  let different = build(&checkpoint(false, LmHead::Different), identity_untied()).unwrap();
  let different = scores(&different, 8);
  assert!(
    tied
      .iter()
      .zip(&different)
      .all(|(a, b)| (a - b).abs() > 1e-4),
    "{tied:?} {different:?}"
  );
  let refused = build(&checkpoint(true, LmHead::Different), identity()).err();
  assert!(
    matches!(refused, Some(CanddingError::TiedEmbeddingsWithLmHead)),
    "{refused:?}"
  );
  let refused = build(&checkpoint(false, LmHead::Absent), identity_untied()).err();
  assert!(
    matches!(refused, Some(CanddingError::MissingLmHead)),
    "{refused:?}"
  );
  for (dir, descriptor) in [
    (checkpoint(false, LmHead::Different), identity()),
    (checkpoint(true, LmHead::Absent), identity_untied()),
  ] {
    let refused = build(&dir, descriptor).err();
    assert!(
      matches!(
        refused,
        Some(CanddingError::UnembeddingDisagreesWithConfig { .. })
      ),
      "{refused:?}"
    );
  }
}
