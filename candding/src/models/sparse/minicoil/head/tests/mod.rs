//! Each test states, in its own doc comment, exactly what it hand-computes and why. `pooling::pool_row` is
//! called directly (bypassing `MiniCoilSparse::forward`) for every test except `query`'s, which drives the
//! struct's own public API through a real, minimal, fully hand-specified encoder — the one place this suite
//! needs to prove the query path really does run it. Fixtures are hand-built tensors over a tiny synthetic
//! two-word vocabulary, never the real 19124-word file or the real encoder checkpoint, matching this part's own
//! scope.

use candle_core::Device;
use candle_core::Tensor;

use super::*;

/// A minimal `minicoil.triplet.model.vocab`-shaped vocabulary with no stem aliases: `Vocab::parse`'s own JSON
/// schema, built from a plain word list rather than a fixture file.
fn vocab(words: &[&str]) -> Vocab {
  let entries: Vec<String> = words.iter().map(|w| format!("{w:?}")).collect();
  let json = format!(
    r#"{{"vocab": [{}], "stem_mapping": {{}}}}"#,
    entries.join(", ")
  );
  Vocab::parse(&json).unwrap()
}

fn stopwords(words: &[&str]) -> Stopwords {
  Stopwords::parse(&words.join("\n"))
}

/// An id-indexed WordPiece vocabulary: `tokens[id]` is that id's own token text. Real callers build this from
/// `jinaai/jina-embeddings-v2-small-en`'s own published tokenizer; these tests hand-pick a handful of ids.
fn token_text(tokens: &[&str]) -> Vec<String> {
  tokens.iter().map(|t| t.to_string()).collect()
}

/// A single recognized word, hand-computed end to end through `pooling::pool_row`. "cat" is the vocabulary's
/// only word (id 1); its own `(hidden=2, embedding=4)` matrix slice is
/// `[[1.0, -1.0, 0.5, 0.3], [0.0, 0.0, 0.0, 0.0]]`, and the one token's hidden state is `[1.0, 0.0]`, so the
/// projection is exactly the matrix's own first row — the second row's weight is irrelevant by construction,
/// since it is multiplied by `0.0`.
///
/// `tanh` and normalization are applied exactly as the formula defines them, computed independently here via
/// `f32::tanh` and the explicit norm/divide arithmetic rather than by calling this crate's own `pooling` helpers.
/// Component 1 (from `-1.0`) normalizes to a negative value and survives anyway: `SparseEmbedding::from_pairs`
/// drops only an exact zero (Phase 3c Part 4 narrowed its rule from "non-positive" for exactly this reason), so
/// all 4 of the word's dense components come back, sign included — a negative, real weight the reference itself
/// computes, not something a port-specific fold silently deletes.
#[test]
fn a_single_recognized_word_end_to_end() {
  let vocab = vocab(&["cat"]);
  let stopwords = stopwords(&[]);
  let tokens = token_text(&["cat"]);
  let matrix = Tensor::from_vec(
    vec![
      0f32, 0., 0., 0., 0., 0., 0., 0., 1.0, -1.0, 0.5, 0.3, 0., 0., 0., 0.,
    ],
    (2, 2, 4),
    &Device::Cpu,
  )
  .unwrap();
  let hidden_row = vec![vec![1.0f32, 0.0]];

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

  let t0 = 1.0f32.tanh();
  let t1 = (-1.0f32).tanh();
  let t2 = 0.5f32.tanh();
  let t3 = 0.3f32.tanh();
  let norm = (t0 * t0 + t1 * t1 + t2 * t2 + t3 * t3).sqrt();
  let tf = 1.0 * (1.2 + 1.0) / (1.0 + 1.2 * (1.0 - 0.75 + 0.75 * 1.0 / 150.0));

  assert_eq!(
    embedding.indices,
    vec![
      index::dense_index(1, 0),
      index::dense_index(1, 1),
      index::dense_index(1, 2),
      index::dense_index(1, 3),
    ]
  );
  let expected = [
    t0 / norm * tf,
    t1 / norm * tf,
    t2 / norm * tf,
    t3 / norm * tf,
  ];
  for (got, want) in embedding.values.iter().zip(expected) {
    assert!((got - want).abs() < 1e-5, "{got} vs {want}");
  }
}

/// Two occurrences of the same word, so both the hidden-state averaging and the term-frequency weight are
/// exercised, as this part's own test list asks for. "cat" appears at two single-token positions with
/// different hidden states, `[1.0, 0.0]` and `[0.0, 1.0]`; the flat average `avg_by_vocab_ids` computes
/// (`pooling.rs`'s own doc) is `[0.5, 0.5]`. The matrix's two rows, `[3, 1, -1, 2]` and `[1, -1, 1, 0]`, are
/// picked so the projection is `0.5·[3,1,-1,2] + 0.5·[1,-1,1,0] = [2, 0, 0, 1]`: components 1 and 2 are exactly
/// zero and drop, and — unlike an earlier draft of this test, which used a matrix that made the two surviving
/// components exactly equal and so left `tanh` free to be silently dropped without failing anything (see this
/// part's own report) — components 0 and 3 are unequal (`2.0` and `1.0`), so `tanh`'s own curvature changes
/// their ratio from the input's `2:1` to `tanh(2):tanh(1)`, and this test is sensitive to that change.
///
/// `doc_len` is 2 (two word-level occurrences survive, both "cat"), and the term-frequency count is also 2 —
/// the word-level occurrence count, not the 2 sub-token positions that happen to coincide with it here because
/// each occurrence is a single token.
#[test]
fn two_occurrences_of_the_same_word_exercise_averaging_and_term_frequency() {
  let vocab = vocab(&["cat"]);
  let stopwords = stopwords(&[]);
  let tokens = token_text(&["cat"]);
  let matrix = Tensor::from_vec(
    vec![
      0f32, 0., 0., 0., 0., 0., 0., 0., 3.0, 1.0, -1.0, 2.0, 1.0, -1.0, 1.0, 0.0,
    ],
    (2, 2, 4),
    &Device::Cpu,
  )
  .unwrap();
  let hidden_row = vec![vec![1.0f32, 0.0], vec![0.0, 1.0]];

  let embedding = pooling::pool_row(
    &hidden_row,
    &[0, 0],
    &tokens,
    &vocab,
    &stopwords,
    &matrix,
    false,
  )
  .unwrap();

  let t0 = 2.0f32.tanh();
  let t3 = 1.0f32.tanh();
  let norm = (t0 * t0 + t3 * t3).sqrt();
  let tf = 2.0 * (1.2 + 1.0) / (2.0 + 1.2 * (1.0 - 0.75 + 0.75 * 2.0 / 150.0));

  assert_eq!(
    embedding.indices,
    vec![index::dense_index(1, 0), index::dense_index(1, 3)]
  );
  let expected = [t0 / norm * tf, t3 / norm * tf];
  for (got, want) in embedding.values.iter().zip(expected) {
    assert!((got - want).abs() < 1e-5, "{got} vs {want}");
  }
}

mod query;
mod resplit;
mod rows;
mod shape;
