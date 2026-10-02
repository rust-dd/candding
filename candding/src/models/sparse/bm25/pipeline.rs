//! `Qdrant/bm25`'s document and query rows: drop bare punctuation, stopwords and tokens over 40 characters, stem,
//! drop empty stems, then weight and hash, in the reference's `_stem` order. A hash collision keeps the larger weight,
//! as `SparseEmbedding::from_pairs` does on every head.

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

/// The published English stopword list the builder compiles in, byte-identical to `Qdrant/bm25`'s `english.txt`.
#[cfg(test)]
fn test_stopwords() -> Stopwords {
  Stopwords::parse(include_str!("../english_stopwords.txt"))
}

#[cfg(test)]
mod tests;
