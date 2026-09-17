//! The three row shapes beyond the two headline tests in `mod`: a row that mixes both index paths, a row of
//! only unrecognized words, and an empty row.

use super::*;

/// A row mixing recognized and unrecognized words, so both index paths appear in one output. `"[CLS]"`, `"cat"`,
/// `"xyzzy"`, `"[SEP]"` reconstruct as four one-token words; the two specials are filtered before either index
/// path runs (`pooling::is_special_token`), leaving `doc_len == 2`.
///
/// "cat" resolves to word id 1; its matrix row `[1,0,0,0]` against hidden state `[1.0, 0.0]` projects to
/// `[1,0,0,0]`, and `tanh` then normalization reduce that to exactly `[1.0, 0, 0, 0]` (component 0's own tanh
/// divided by itself), so components 1–3 are exactly zero and drop, leaving one dense entry at
/// `index::dense_index(1, 0)`. "xyzzy" resolves to nothing in a vocabulary that only contains "cat", so it
/// falls to `index::hashed_index("xyzzy")` with weight `tf` alone. Both terms have the same count (1) over the
/// same `doc_len` (2), so both weights are numerically identical — the test asserts that directly rather than
/// computing the hash's own numeric value by hand, and separately asserts the one fact this design guarantees
/// regardless of what any hash happens to equal: a dense index is always below the hashed range's own shift
/// (128 000, pinned in `index::tests::shift_and_range_match_the_reference_derivation`), so the two can never
/// collide and the dense one always sorts first.
#[test]
fn a_row_mixing_recognized_and_unrecognized_words_uses_both_index_paths() {
  let vocab = vocab(&["cat"]);
  let stopwords = stopwords(&[]);
  let tokens = token_text(&["[CLS]", "cat", "xyzzy", "[SEP]"]);
  let matrix = Tensor::from_vec(
    vec![
      0f32, 0., 0., 0., 0., 0., 0., 0., 1.0, 0., 0., 0., 0., 0., 0., 0.,
    ],
    (2, 2, 4),
    &Device::Cpu,
  )
  .unwrap();
  let hidden_row = vec![
    vec![0.0f32, 0.0],
    vec![1.0, 0.0],
    vec![0.0, 0.0],
    vec![0.0, 0.0],
  ];

  let embedding = pooling::pool_row(
    &hidden_row,
    &[0, 1, 2, 3],
    &tokens,
    &vocab,
    &stopwords,
    &matrix,
    false,
  )
  .unwrap();

  let tf = 1.0 * (1.2 + 1.0) / (1.0 + 1.2 * (1.0 - 0.75 + 0.75 * 2.0 / 150.0));
  let dense = index::dense_index(1, 0);
  let hashed = index::hashed_index("xyzzy");

  assert!(dense < 128_000, "{dense}");
  assert!(hashed >= 128_000, "{hashed}");
  assert_eq!(embedding.indices, vec![dense, hashed]);
  for &got in &embedding.values {
    assert!((got - tf).abs() < 1e-5, "{got} vs {tf}");
  }
}

/// A row of only unrecognized words: neither "foo" nor "bar" is in a vocabulary that only contains "cat", so
/// both fall to the hashed path and there is no dense entry at all. Both have count 1 over `doc_len == 2`, so
/// both carry the same weight; the two hashes are not asserted equal to each other (a collision between them
/// is astronomically unlikely but not the property this test is about), only that every index this row
/// produces is a hashed one.
#[test]
fn a_row_of_only_unrecognized_words_produces_only_hashed_entries() {
  let vocab = vocab(&["cat"]);
  let stopwords = stopwords(&[]);
  let tokens = token_text(&["foo", "bar"]);
  let matrix = Tensor::from_vec(vec![0f32; 16], (2, 2, 4), &Device::Cpu).unwrap();
  let hidden_row = vec![vec![0.0f32, 0.0], vec![0.0, 0.0]];

  let embedding = pooling::pool_row(
    &hidden_row,
    &[0, 1],
    &tokens,
    &vocab,
    &stopwords,
    &matrix,
    false,
  )
  .unwrap();

  let tf = 1.0 * (1.2 + 1.0) / (1.0 + 1.2 * (1.0 - 0.75 + 0.75 * 2.0 / 150.0));
  let mut expected = [index::hashed_index("foo"), index::hashed_index("bar")];
  expected.sort_unstable();

  assert_eq!(embedding.indices, expected);
  assert!(
    embedding.indices.iter().all(|&i| i >= 128_000),
    "{:?}",
    embedding.indices
  );
  for &got in &embedding.values {
    assert!((got - tf).abs() < 1e-5, "{got} vs {tf}");
  }
}

/// A bare punctuation token — WordPiece isolates a sentence-ending period as its own token, measured directly
/// against `jinaai/jina-embeddings-v2-small-en`'s own `tokenizer.json` (`"...dog."` tokenizes to `[..., "dog",
/// ".", "[SEP]"]`), so this is not a contrived input. Before `pooling::is_bare_punctuation` existed, `"."`
/// reconstructed as its own one-token "word", matched neither the vocabulary nor a stopword, and fell to the
/// unrecognized-hash path with a real term-frequency weight — one spurious entry, and worse, one extra count
/// toward `doc_len`, which every *other* word's own weight in the row is computed from: the harm is a reweighted
/// document, not merely an extra index. A test that only counted entries, or only checked that no hashed index
/// appeared, would still pass under a version of this bug that left the index list alone but corrupted every
/// weight in the row (for instance, one that counted a dropped token toward `doc_len` without ever emitting an
/// index for it) — so the *first* assertion below never inspects the hashed range at all, on purpose: it
/// compares `values[0]` between two rows, this one and a second, punctuation-free control row built from the
/// same vocabulary, matrix and hidden state. "cat"'s own dense index (4) always sorts before any hashed one
/// (>= 128 000), so `values[0]` names "cat"'s own weight in both rows regardless of whatever else either row's
/// vector holds past it, which is what makes this comparison isolate the one property in question: a correctly
/// filtered punctuation token contributes nothing, so "cat"'s own weight must be bit-for-bit identical whether
/// or not the row also contains a bare `.`. Removing the filter changes `doc_len` from 1 to 2 for the
/// punctuation row alone, which moves its saturation term-frequency (`1.6845` at `doc_len=1` against `1.6768`
/// at `doc_len=2`, a real, non-coincidental difference) and so moves "cat"'s own weight there while the control
/// row's stays put. Confirmed by mutation (this part's own report): dropping the filter fails this exact
/// assertion, `values[0]` differing between the two rows, before the index-list assertion that follows it is
/// ever reached.
#[test]
fn a_bare_punctuation_token_never_moves_a_recognized_words_own_weight() {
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

  let punctuated_tokens = token_text(&["[CLS]", "cat", ".", "[SEP]"]);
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
    control.indices,
    vec![index::dense_index(1, 0)],
    "control row (no punctuation)"
  );
  // "cat"'s own dense index (4) is always smaller than any hashed index (>= 128 000), so `values[0]` names
  // "cat"'s own weight in both rows regardless of whatever else the punctuated row's own vector holds past it —
  // comparing this position first, before the index lists, means a failure here can only ever be read as "the
  // recognized word's own weight moved," never as "a second entry showed up," which is the one property this
  // test exists to isolate.
  assert_eq!(
    punctuated.values[0], control.values[0],
    "\"cat\"'s own weight must not move just because the row also contains a bare \".\""
  );
  assert_eq!(
    punctuated.indices, control.indices,
    "a correctly filtered punctuation token must add no index of its own"
  );

  let tf = 1.0 * (1.2 + 1.0) / (1.0 + 1.2 * (1.0 - 0.75 + 0.75 * 1.0 / 150.0));
  assert!(
    (control.values[0] - tf).abs() < 1e-5,
    "{} vs {tf}",
    control.values[0]
  );
}

/// An empty row: zero tokens in, zero entries out. `words::reconstruct` returns nothing for an empty token
/// list, so `pooling::pool_row` never enters either index path and never builds a tensor at all.
#[test]
fn an_empty_row_produces_an_empty_embedding() {
  let vocab = vocab(&["cat"]);
  let stopwords = stopwords(&[]);
  let tokens = token_text(&["cat"]);
  let matrix = Tensor::from_vec(vec![0f32; 16], (2, 2, 4), &Device::Cpu).unwrap();
  let hidden_row: Vec<Vec<f32>> = vec![];

  let embedding = pooling::pool_row(
    &hidden_row,
    &[],
    &tokens,
    &vocab,
    &stopwords,
    &matrix,
    false,
  )
  .unwrap();

  assert!(embedding.is_empty());
}
