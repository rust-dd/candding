use super::*;

/// Builds the expected row from `(stem, count)` pairs at a given `doc_len`, computing each weight through the
/// same `term_frequency::saturation`/`bm25_hash` this module calls — so this test is checking that the right
/// stems survive with the right counts and the right `doc_len`, not re-deriving the saturation formula or the
/// hash by hand (both are already pinned against the reference in their own modules).
fn expected(pairs: &[(&str, u32)], doc_len: u32) -> SparseEmbedding {
  SparseEmbedding::from_pairs(
    pairs
      .iter()
      .map(|&(stem, count)| (bm25_hash(stem), term_frequency::saturation(count, doc_len))),
  )
}

/// The shared `short` fixture (`"The quick brown fox jumps over the lazy dog."`), measured against a real run of
/// the hand-reconstructed reference in this session: 9 raw tokens, `the`/`over`/`the` dropped as stopwords, 6
/// survivors each occurring once. Reaches the stopword filter (twice, both instances of "the") and the stemmer
/// ("jumps" -> "jump", "lazy" -> "lazi"); reaches neither the punctuation filter nor the length cap.
#[test]
fn short_fixture_matches_the_reference() {
  let stopwords = test_stopwords();
  let got = embed_document("The quick brown fox jumps over the lazy dog.", &stopwords);
  let want = expected(
    &[
      ("brown", 1),
      ("dog", 1),
      ("fox", 1),
      ("jump", 1),
      ("lazi", 1),
      ("quick", 1),
    ],
    6,
  );
  assert_eq!(got, want);
}

/// The shared `empty` and `whitespace` fixtures both tokenize to nothing, so both produce the empty row —
/// reaching neither the stopword filter, the punctuation filter, the length cap, nor the stemmer at all.
#[test]
fn empty_and_whitespace_fixtures_produce_empty_rows() {
  let stopwords = test_stopwords();
  assert!(embed_document("", &stopwords).is_empty());
  assert!(embed_document("   \n\t  ", &stopwords).is_empty());
}

/// The shared `code` fixture. Measured: 18 raw tokens, `i`/`i`/`as` dropped as stopwords, 15 survivors; `f32` and
/// `xs` each occur twice (`Vec<f32>` and `as f32`; `let xs` and the later `xs` reference), `0` occurs twice
/// (`0..10` and `0.5`), every other survivor occurs once. Reaches the stopword filter and the digit/letter mix
/// `is_word` must treat as ordinary word characters; reaches neither the punctuation filter (every symbol in this
/// fixture vanishes in `tokenizer::tokenize` before a token forms around it) nor the length cap.
#[test]
fn code_fixture_matches_the_reference_including_repeated_tokens() {
  let stopwords = test_stopwords();
  let text = "fn main() { let xs: Vec<f32> = (0..10).map(|i| i as f32 * 0.5).collect(); println!(\"{:?}\", xs); }";
  let got = embed_document(text, &stopwords);
  let want = expected(
    &[
      ("0", 2),
      ("10", 1),
      ("5", 1),
      ("collect", 1),
      ("f32", 2),
      ("fn", 1),
      ("let", 1),
      ("main", 1),
      ("map", 1),
      ("println", 1),
      ("vec", 1),
      ("xs", 2),
    ],
    15,
  );
  assert_eq!(got, want);
}

/// The shared `batch_a` fixture (`"Embeddings map text to vectors."`): `to` dropped as a stopword, the other four
/// stemmed (`embeddings` -> `embed`, `vectors` -> `vector`) and each occurring once in a four-token document.
#[test]
fn batch_a_fixture_matches_the_reference() {
  let stopwords = test_stopwords();
  let got = embed_document("Embeddings map text to vectors.", &stopwords);
  let want = expected(&[("embed", 1), ("map", 1), ("text", 1), ("vector", 1)], 4);
  assert_eq!(got, want);
}

/// The shared `batch_c` fixture (`"Short."`): one surviving stem, `doc_len == 1`.
#[test]
fn batch_c_fixture_matches_the_reference() {
  let stopwords = test_stopwords();
  let got = embed_document("Short.", &stopwords);
  let want = expected(&[("short", 1)], 1);
  assert_eq!(got, want);
}

/// The one reachable case of the punctuation filter in this whole pipeline: a lone `_` survives tokenization
/// (it is a Unicode word character) and is dropped only here, by `is_bare_punctuation`, not by the tokenizer.
/// None of the nine shared fixtures contain a bare underscore, so this is a dedicated case, matching this
/// milestone's own measured finding that `_` is the only character that is simultaneously a Unicode word
/// character and Unicode-punctuation-category.
#[test]
fn a_lone_underscore_is_dropped_by_the_punctuation_filter() {
  let stopwords = test_stopwords();
  let got = embed_document("hello _ world", &stopwords);
  let want = expected(&[("hello", 1), ("world", 1)], 2);
  assert_eq!(got, want);
}

/// The length cap, at its own exact boundary: a 40-character token survives (`token_max_length` is `<=`, not
/// `<`) and still gets stemmed (a trailing "y" after a consonant run becomes "i" under Snowball English, so the
/// surviving stem is one character different from the raw 40-character token — a real stemmer artifact, not a
/// copy error in this test); a 41-character token is dropped outright, before the stemmer ever sees it.
#[test]
fn the_length_cap_keeps_exactly_forty_characters_and_drops_forty_one() {
  let stopwords = test_stopwords();
  let text = format!("a {} b {} c", "x".repeat(41), "y".repeat(40));
  let got = embed_document(&text, &stopwords);
  // "a" is a stopword; the 41-character run is dropped by the length cap; "b" and "c" and the stemmed
  // 40-character run survive once each in a three-token document.
  let want = expected(
    &[
      ("b", 1),
      ("c", 1),
      ("yyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyi", 1),
    ],
    3,
  );
  assert_eq!(got, want);
}

/// Case has no effect on the surviving stem: `SimpleTokenizer.tokenize` lowercases before this module ever sees
/// a token. `"RUNNING"`/`"Runner"`/`"ran"`/`"QUICKLY"` stem to `"run"`/`"runner"`/`"ran"`/`"quick"`; `"The"` drops
/// as a stopword regardless of case.
#[test]
fn stemming_and_stopwords_are_case_insensitive() {
  let stopwords = test_stopwords();
  let got = embed_document("The RUNNING Runner ran QUICKLY", &stopwords);
  let want = expected(&[("quick", 1), ("ran", 1), ("run", 1), ("runner", 1)], 4);
  assert_eq!(got, want);
}

/// `remove_non_alphanumeric` blanks the apostrophe in `"model's"` to a space rather than deleting it, so it
/// tokenizes as two words, `"model"` and `"s"` — and `"s"` is itself a real entry in the published English
/// stopword list (line 127 of the fetched file), so it drops there, not because it is a one-character token.
#[test]
fn a_possessive_apostrophe_splits_into_two_tokens_and_the_fragment_is_a_real_stopword() {
  let stopwords = test_stopwords();
  assert!(stopwords.contains("s"));
  let got = embed_document("the model's parameters", &stopwords);
  let want = expected(&[("model", 1), ("paramet", 1)], 2);
  assert_eq!(got, want);
}

/// The shared `multilingual` fixture. Measured: all 8 raw tokens survive (this list has no English stopwords in
/// it at all — a real, checked fact, not an oversight); the Hungarian and French words tokenize and lowercase
/// correctly and pass through the English stemmer essentially unchanged (it does not know their languages'
/// suffixes); the Japanese clause becomes one single, undivided token, the reference's own documented limitation
/// for a script with no whitespace between words (see `tokenizer`'s own test of the same fact) — this port
/// inherits it rather than fixing it, since fixing it would mean writing a language-aware segmenter the
/// reference itself does not have either.
#[test]
fn multilingual_fixture_reaches_no_stopword_or_punctuation_path_and_keeps_every_token() {
  let stopwords = test_stopwords();
  let text = "Árvíztűrő tükörfúrógép — 東京タワーは高いです。Ça va très bien, merci!";
  let got = embed_document(text, &stopwords);
  let want = expected(
    &[
      ("árvíztűrő", 1),
      ("tükörfúrógép", 1),
      ("東京タワーは高いです", 1),
      ("ça", 1),
      ("va", 1),
      ("très", 1),
      ("bien", 1),
      ("merci", 1),
    ],
    8,
  );
  assert_eq!(got, want);
}

/// The query path: unique stems only, uniform weight `1.0`, no term-frequency formula — `"lazy"`'s repeat would
/// change the passage row's own weight (a repeated stem changes `count`) but the query row never counts at all.
#[test]
fn query_path_hashes_unique_stems_at_a_uniform_weight() {
  let stopwords = test_stopwords();
  let got = embed_query("dog dog cat", &stopwords);
  let want = SparseEmbedding::from_pairs([(bm25_hash("dog"), 1.0f32), (bm25_hash("cat"), 1.0f32)]);
  assert_eq!(got, want);
  assert_eq!(
    got.len(),
    2,
    "a repeated stem contributes one entry, not two"
  );
}

/// The query path shares its filtering with the document path: a stopword and a lone underscore are both
/// dropped the same way.
#[test]
fn query_path_shares_the_same_filters_as_the_document_path() {
  let stopwords = test_stopwords();
  let got = embed_query("the _ dog", &stopwords);
  let want = SparseEmbedding::from_pairs([(bm25_hash("dog"), 1.0f32)]);
  assert_eq!(got, want);
}

/// A stem repeated across a document shares one weight, scaled by `term_frequency::saturation` over the whole
/// document's own `doc_len` — the same structural property the shared `long` and `batch_b` fixtures exercise at
/// a larger scale. Measured directly against a real run of the reference in this milestone's own report: `long`
/// (twelve repeats of one paragraph, only a leading part number changing) produces 57 distinct stems over 576
/// surviving tokens, every stem from the repeated body sharing one weight and each of its twelve distinct part
/// numbers sharing a different, higher one; `batch_b` produces 17 distinct stems over 17 survivors, each
/// occurring once, so it exercises the filters and the stemmer at that fixture's own scale but not this
/// repetition property. This test reproduces the same shape at a size a unit test can pin by hand rather than
/// embedding either fixture's own full text.
#[test]
fn a_stem_repeated_across_a_document_shares_one_weight_scaled_by_saturation() {
  let stopwords = test_stopwords();
  let got = embed_document("alpha beta alpha gamma alpha", &stopwords);
  let want = expected(&[("alpha", 3), ("beta", 1), ("gamma", 1)], 5);
  assert_eq!(got, want);
  assert_ne!(
    term_frequency::saturation(3, 5),
    term_frequency::saturation(1, 5),
    "a thrice-repeated stem must not collapse to the same weight as a once-only one"
  );
}
