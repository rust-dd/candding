//! `Bm25._stem`, `Bm25._term_frequency`, `Bm25.compute_token_id` and `Bm25.query_embed`, composed into the two
//! functions `embed::bm25::Bm25TextEmbedding` calls: one document (passage) row, one query row. Nothing here
//! owns a stopword list or a language — both are handed in by reference, which is what lets the tests below
//! drive this module with plain strings and no builder.
//!
//! **Filter order matches `_stem`'s own** (`fastembed/sparse/bm25.py:238-256`, read directly this session): drop
//! a token that is bare punctuation, drop one that is a stopword, drop one longer than 40 characters, then stem
//! it and drop it again if stemming produced an empty string. All four checks are independent of one another (no
//! check's outcome depends on an earlier one having run), so this order is for fidelity to the source, not
//! because a different order would compute something different.
//!
//! **Hash collisions are not special-cased.** Two different stems hashing to the same 31-bit index is
//! astronomically unlikely for a real document and structurally unavoidable with any fixed-width hash; the
//! reference's own `dict`-keyed `tf_map` would let whichever stem's insertion came last silently overwrite the
//! other's weight, where `SparseEmbedding::from_pairs` keeps the larger of the two instead — the same fold rule
//! every other head in this catalog already applies uniformly. This is a deliberate choice to stay consistent
//! with the rest of the catalog rather than reproduce one reference's own incidental `dict`-overwrite order for an
//! input this reconstruction has not observed occurring even once.

use std::collections::HashMap;
use std::collections::HashSet;

use super::super::hash::bm25_hash;
use super::super::punctuation::is_bare_punctuation;
use super::super::stemmer::stem;
use super::super::stopwords::Stopwords;
use super::term_frequency;
use super::tokenizer;
use crate::sparse::SparseEmbedding;

/// `Bm25.__init__`'s own `token_max_length: int = 40` default; fastembed's catalog record for this exact model
/// never overrides it.
const TOKEN_MAX_LENGTH: usize = 40;

/// `_stem`: `tokens` is already lowercase (`SimpleTokenizer.tokenize`'s own output), so the reference's
/// `lower_token = token.lower()` is a no-op repeated here implicitly rather than spelled out a second time.
fn stem_tokens(tokens: Vec<String>, stopwords: &Stopwords) -> Vec<String> {
  tokens
    .into_iter()
    .filter(|token| !is_bare_punctuation(token))
    .filter(|token| !stopwords.contains(token))
    .filter(|token| token.chars().count() <= TOKEN_MAX_LENGTH)
    .map(|token| stem(&token))
    .filter(|stemmed| !stemmed.is_empty())
    .collect()
}

fn tokenize_and_stem(text: &str, stopwords: &Stopwords) -> Vec<String> {
  let cleaned = tokenizer::remove_non_alphanumeric(text);
  stem_tokens(tokenizer::tokenize(&cleaned), stopwords)
}

/// `Bm25.raw_embed`: count occurrences of each stem, then weight each by `term_frequency::saturation` over the
/// document's own total surviving-stem count, and hash. An empty result (every fixture with no surviving stem,
/// or an empty document) is a real, valid `SparseEmbedding::from_pairs([])`, not a special case.
pub(crate) fn embed_document(text: &str, stopwords: &Stopwords) -> SparseEmbedding {
  let stems = tokenize_and_stem(text, stopwords);
  let doc_len = stems.len() as u32;
  let mut counts: HashMap<String, u32> = HashMap::new();
  for stemmed in stems {
    *counts.entry(stemmed).or_insert(0) += 1;
  }
  SparseEmbedding::from_pairs(counts.into_iter().map(|(stemmed, count)| {
    (
      bm25_hash(&stemmed),
      term_frequency::saturation(count, doc_len),
    )
  }))
}

/// `Bm25.query_embed`: every *unique* surviving stem hashed at a flat weight of `1.0`, no term-frequency formula
/// at all — the same network-free query shortcut `bm42`'s own `pool_query_row` takes, transcribed from a
/// different reference function this time (`bm25.py:314-330`, not `bm42.py`'s).
pub(crate) fn embed_query(text: &str, stopwords: &Stopwords) -> SparseEmbedding {
  let stems: HashSet<String> = tokenize_and_stem(text, stopwords).into_iter().collect();
  SparseEmbedding::from_pairs(
    stems
      .into_iter()
      .map(|stemmed| (bm25_hash(&stemmed), 1.0f32)),
  )
}

/// The real, published English stopword list, byte-identical to `Qdrant/bm25`'s own `english.txt`
/// (`git hash-object` against a fresh download: `1280aa3b08d64b846272b2d23314377200db36e9`, this milestone's own
/// report) — the same file `embed::bm25::Bm25TextEmbeddingBuilder::build` compiles in for real use, so a test
/// against this helper is a test against what a caller actually gets, not a hand-written stand-in list.
#[cfg(test)]
fn test_stopwords() -> Stopwords {
  Stopwords::parse(include_str!("../english_stopwords.txt"))
}

#[cfg(test)]
mod tests;
