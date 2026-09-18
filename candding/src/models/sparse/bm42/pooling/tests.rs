//! Every test drives `pool_row`/`pool_query_row` directly with hand-built `pooled`/`ids`/`token_text` slices —
//! no tensor, no device, no loaded checkpoint, the same reasoning `minicoil::pooling`'s own tests give for doing
//! the same. `head::tests` is the one place a real (if tiny) `BertModel` is built, to prove the attention
//! extraction feeding into this module is wired correctly; everything below assumes that wiring and tests only
//! what happens once a row's own pooled, masked attention weight already exists as a plain `&[f32]`.

use super::*;

fn stopwords(words: &[&str]) -> Stopwords {
  Stopwords::parse(&words.join("\n"))
}

fn token_text(tokens: &[&str]) -> Vec<String> {
  tokens.iter().map(|t| t.to_string()).collect()
}

fn rescore(weight: f32) -> f32 {
  (1.0 + weight).ln().powf(ALPHA)
}

/// A word split across two WordPiece pieces sums the pooled attention over its own span — `0.3 + 0.2`, not their
/// mean (`0.25`) and not either piece alone — before it is stemmed and hashed as one unit. `un`/`##happy` is
/// otherwise an ordinary word: no stopword, no punctuation, no special token, so this isolates the span-sum step
/// from every other filter this module applies.
#[test]
fn a_word_split_into_two_pieces_sums_its_attention_across_the_span() {
  let stopwords = stopwords(&[]);
  let tokens = token_text(&["un", "##happy"]);
  let embedding = pool_row(&[0.3, 0.2], &[0, 1], &tokens, &stopwords);
  let expected_index = bm25_hash(&stem("unhappy"));
  assert_eq!(embedding.indices, vec![expected_index]);
  let want = rescore(0.5);
  assert!(
    (embedding.values[0] - want).abs() < 1e-6,
    "{} vs {want} (a mean over the span would give {})",
    embedding.values[0],
    rescore(0.25)
  );
}

/// A stopword contributes no entry at all, regardless of how much attention mass it carries.
#[test]
fn a_stopword_contributes_nothing() {
  let stopwords = stopwords(&["the"]);
  let tokens = token_text(&["the"]);
  let embedding = pool_row(&[0.9], &[0], &tokens, &stopwords);
  assert!(embedding.is_empty());
}

/// A word that is exactly one of Python's own 32 ASCII `string.punctuation` characters contributes nothing —
/// `bm42.py`'s own `token in self.punctuation` check, transcribed as `is_ascii_punctuation`.
#[test]
fn a_bare_ascii_punctuation_character_contributes_nothing() {
  let stopwords = stopwords(&[]);
  let tokens = token_text(&["."]);
  let embedding = pool_row(&[0.5], &[0], &tokens, &stopwords);
  assert!(embedding.is_empty());
}

/// `[CLS]`/`[SEP]`/`[PAD]`/`[UNK]`/`[MASK]` contribute nothing regardless of their own attention weight — the
/// same special-token drop `minicoil::pooling::pool_row` applies, needed here for the same reason: a real
/// WordPiece encoding always carries at least the first two, and neither one is a word this model scores.
#[test]
fn special_tokens_contribute_nothing() {
  let stopwords = stopwords(&[]);
  let tokens = token_text(&["[CLS]", "cat", "[SEP]"]);
  let embedding = pool_row(&[0.7, 0.2, 0.6], &[0, 1, 2], &tokens, &stopwords);
  assert_eq!(embedding.indices, vec![bm25_hash(&stem("cat"))]);
}

/// **The documented divergence from `minicoil`.** `minicoil` would re-split a word it could not resolve into its
/// word-character pieces (`clean_words::resplit`), so `"cat!dog"` becomes two survivors, `"cat"` and `"dog"`.
/// `bm42` has no such step: `_filter_pair_tokens` only ever drops a word that IS one ASCII punctuation character,
/// never one that merely contains one, so `"cat!dog"` — arriving as one WordPiece token here, to isolate this
/// filter from word reconstruction — survives whole, as a single unit, stemmed and hashed under its own literal
/// text embedded punctuation and all. Proven here by the output carrying exactly one entry, not two, and that
/// one entry's own index depending on the *whole* string rather than on `"cat"` alone.
#[test]
fn a_word_with_embedded_punctuation_survives_whole_rather_than_being_split() {
  let stopwords = stopwords(&[]);
  let tokens = token_text(&["cat!dog"]);
  let embedding = pool_row(&[0.4], &[0], &tokens, &stopwords);
  assert_eq!(
    embedding.len(),
    1,
    "must be one survivor, not resplit into two"
  );
  assert_eq!(embedding.indices, vec![bm25_hash(&stem("cat!dog"))]);
  assert_ne!(
    embedding.indices,
    vec![bm25_hash(&stem("cat"))],
    "must not have been cleaned down to its first word-character run"
  );
}

/// Three occurrences sharing one stem — `"run"`, `"running"` (stems to `"run"`, pinned in `stemmer`'s own
/// tests), and `"run"` again — fold to the *maximum* pooled weight among them, `0.9`, not their sum (`1.3`) and
/// not the first or last occurrence encountered. `HashMap` iteration order is not insertion order, so a fold
/// that depended on encounter order rather than genuinely taking a maximum would be free to fail intermittently;
/// this input's own maximum sits in the middle position specifically so neither "first" nor "last" coincides
/// with the right answer.
#[test]
fn duplicate_stems_within_one_row_fold_by_maximum_not_sum() {
  let stopwords = stopwords(&[]);
  let tokens = token_text(&["run", "running", "run"]);
  let embedding = pool_row(&[0.3, 0.9, 0.1], &[0, 1, 2], &tokens, &stopwords);
  assert_eq!(embedding.indices, vec![bm25_hash(&stem("run"))]);
  let want = rescore(0.9);
  assert!(
    (embedding.values[0] - want).abs() < 1e-6,
    "{} vs {want} (summing all three would give {})",
    embedding.values[0],
    rescore(1.3)
  );
}

/// The rescore formula itself, `ln(1 + value) ^ alpha` at this model's own `alpha = 0.5` — pinned against
/// `f32`'s own `ln`/`powf` on a round input rather than a value already produced by `pool_row`, so this test
/// fails independently of whether the span-sum or the max-fold above are also broken.
#[test]
fn the_rescore_formula_is_log1p_to_the_alpha_power() {
  let stopwords = stopwords(&[]);
  let tokens = token_text(&["xyzzy"]);
  let embedding = pool_row(&[1.0], &[0], &tokens, &stopwords);
  let want = 2.0f32.ln().powf(0.5);
  assert!(
    (embedding.values[0] - want).abs() < 1e-6,
    "{} vs {want}",
    embedding.values[0]
  );
}

/// The query path never sees an attention weight at all — `pool_query_row`'s own signature takes none — and
/// weighs every *unique* surviving stem at a flat `1.0` regardless of repetition: `"cat"` appears twice and
/// still contributes one entry at `1.0`, not two entries and not `2.0`.
#[test]
fn the_query_path_weighs_every_unique_stem_at_one_regardless_of_repetition() {
  let stopwords = stopwords(&[]);
  let tokens = token_text(&["cat", "dog", "cat"]);
  let embedding = pool_query_row(&[0, 1, 0], &tokens, &stopwords);
  let mut indices = embedding.indices.clone();
  indices.sort_unstable();
  let mut expected = vec![bm25_hash(&stem("cat")), bm25_hash(&stem("dog"))];
  expected.sort_unstable();
  assert_eq!(indices, expected);
  assert!(
    embedding.values.iter().all(|&v| v == 1.0),
    "{:?}",
    embedding.values
  );
}

/// The query path applies the same drop rule as the passage path: a stopword, a special token and a bare ASCII
/// punctuation character all vanish rather than being hashed at weight `1.0`.
#[test]
fn the_query_path_drops_stopwords_specials_and_bare_punctuation() {
  let stopwords = stopwords(&["the"]);
  let tokens = token_text(&["[CLS]", "the", ".", "fox", "[SEP]"]);
  let embedding = pool_query_row(&[0, 1, 2, 3, 4], &tokens, &stopwords);
  assert_eq!(embedding.indices, vec![bm25_hash(&stem("fox"))]);
}
