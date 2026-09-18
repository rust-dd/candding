//! `pooling::clean_words::resplit` proven end to end through `pool_row`, not only in its own unit tests: these
//! drive the exact same "cat" control-row comparison `rows.rs`'s own bare-punctuation test uses, so a failure
//! here reads the same way — "cat"'s own weight or index list moved because of a word that must not have
//! contributed anything to it — and each test's own doc names the mutation that would make it fail.

use super::*;

/// A word built entirely from multi-character punctuation — the shape `is_bare_punctuation` cannot catch, since
/// it only ever matches one character — must vanish as completely as the single-character case `rows.rs` already
/// covers: no index of its own, and no shift in `doc_len` that would move "cat"'s own weight. `"..."` is not
/// contrived: it is a real token in `jinaai/jina-embeddings-v2-small-en`'s own vocabulary (id 2133), just one a
/// real tokenizer's pre-tokenizer never actually emits for ordinary text (each `.` is already isolated before
/// WordPiece runs) — this test drives it as a hand-fed token anyway, since `pool_row` takes already-reconstructed
/// text and cannot tell the difference. Before `clean_words::resplit` existed, `"..."` would have been stemmed
/// and hashed as one three-character blob instead of vanishing, moving `doc_len` from 1 to 2 exactly the way the
/// single-character mutation in `rows.rs` does.
#[test]
fn a_multi_character_punctuation_token_contributes_nothing() {
  let vocab = vocab(&["cat"]);
  let stopwords = stopwords(&[]);
  let matrix = Tensor::from_vec(
    vec![
      0f32, 0., 0., 0., 0., 0., 0., 0., 1.0, 0., 0., 0., 0., 0., 0., 0.,
    ],
    (2, 2, 4),
    &Device::Cpu,
  )
  .unwrap();

  let control_tokens = token_text(&["[CLS]", "cat", "[SEP]"]);
  let control_hidden = vec![vec![0.0f32, 0.0], vec![1.0, 0.0], vec![0.0, 0.0]];
  let control = pooling::pool_row(
    &control_hidden,
    &[0, 1, 2],
    &control_tokens,
    &vocab,
    &stopwords,
    &matrix,
    false,
  )
  .unwrap();

  let punctuated_tokens = token_text(&["[CLS]", "cat", "...", "[SEP]"]);
  let punctuated_hidden = vec![
    vec![0.0f32, 0.0],
    vec![1.0, 0.0],
    vec![0.0, 0.0],
    vec![0.0, 0.0],
  ];
  let punctuated = pooling::pool_row(
    &punctuated_hidden,
    &[0, 1, 2, 3],
    &punctuated_tokens,
    &vocab,
    &stopwords,
    &matrix,
    false,
  )
  .unwrap();

  assert_eq!(
    punctuated.indices, control.indices,
    "a multi-character punctuation token must add no index of its own"
  );
  assert_eq!(
    punctuated.values[0], control.values[0],
    "\"cat\"'s own weight must not move just because the row also contains a bare \"...\""
  );
}

/// The reference's own worked example: a word that carries one non-word, non-punctuation character alongside a
/// real character — `"9°"`, a degree sign WordPiece leaves glued to its digit because it is neither `\w` nor
/// `P*`-category punctuation — must hash under the subword its word characters spell (`"9"`), not under its own
/// unsplit text. Before `clean_words::resplit` existed, `pool_row` stemmed and hashed `"9°"` whole; this asserts
/// the row's one hashed index is exactly `index::hashed_index("9")`, which only holds if the word was actually
/// re-split before hashing — hashing `"9°"` itself lands at a different index (checked directly below, not just
/// assumed), so this test fails under that mutation rather than merely under a hand-inspected diff.
#[test]
fn a_word_with_one_embedded_non_word_character_hashes_under_its_word_characters() {
  let vocab = vocab(&["cat"]);
  let stopwords = stopwords(&[]);
  let tokens = token_text(&["9°"]);
  let matrix = Tensor::from_vec(vec![0f32; 16], (2, 2, 4), &Device::Cpu).unwrap();
  let hidden_row = vec![vec![0.0f32, 0.0]];

  let embedding = pooling::pool_row(
    &hidden_row,
    &[0],
    &tokens,
    &vocab,
    &stopwords,
    &matrix,
    false,
  )
  .unwrap();

  let expected = index::hashed_index("9");
  let under_the_old_unsplit_behavior = index::hashed_index("9°");
  assert_ne!(
    expected, under_the_old_unsplit_behavior,
    "this test cannot distinguish the fix from the mutation if the two hash the same"
  );
  assert_eq!(embedding.indices, vec![expected]);
}

/// A word with a non-word character *between* two word-character runs splits into two independently hashed
/// subwords, not one blob and not a dropped word: `"cat!dog"` cleans to `"cat dog"` and each side survives on
/// its own, so this row's two indices are exactly `hashed_index("cat")` and `hashed_index("dog")` — proving the
/// multi-survivor case `clean_words::resplit`'s own unit tests cover in isolation also reaches all the way
/// through `pool_row`'s grouping and hashing, not just the single-survivor case the other two tests above check.
#[test]
fn a_word_with_an_embedded_separator_produces_two_independently_hashed_entries() {
  let vocab = vocab(&["cat"]);
  let stopwords = stopwords(&[]);
  let tokens = token_text(&["cat!dog"]);
  let matrix = Tensor::from_vec(vec![0f32; 16], (2, 2, 4), &Device::Cpu).unwrap();
  let hidden_row = vec![vec![0.0f32, 0.0]];

  let embedding = pooling::pool_row(
    &hidden_row,
    &[0],
    &tokens,
    &vocab,
    &stopwords,
    &matrix,
    false,
  )
  .unwrap();

  let mut expected = [index::hashed_index("cat"), index::hashed_index("dog")];
  expected.sort_unstable();
  assert_eq!(embedding.indices, expected);
  // Two surviving subwords from one reconstructed word occurrence, `doc_len == 2`: both weights equal the same
  // single-occurrence-at-doc-len-2 term frequency `rows.rs`'s own two-unrecognized-word test already pins.
  let tf = 1.0 * (1.2 + 1.0) / (1.0 + 1.2 * (1.0 - 0.75 + 0.75 * 2.0 / 150.0));
  for &got in &embedding.values {
    assert!((got - tf).abs() < 1e-5, "{got} vs {tf}");
  }
}
