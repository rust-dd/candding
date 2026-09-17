//! The single Snowball stemmer every resolution and hashing path in this model shares.
//!
//! `Qdrant/minicoil-v1` is hardcoded to English: the reference's own model-to-language table names only this
//! one repository id, mapped to `"english"` (`fastembed/sparse/minicoil.py::_MODEL_TO_LANGUAGE`), so there is no
//! language to choose and nothing to configure here.

use rust_stemmers::Algorithm;
use rust_stemmers::Stemmer;

/// Reduces `word` to its Snowball English stem, the same algorithm the reference's own stemmer binding wraps:
/// `py_rust_stemmers` is a Python wrapper around the `rust_stemmers` crate this function calls, published under
/// that same name on crates.io. `Stemmer::create` is a cheap match over a handful of function pointers with no
/// allocation of its own, so building one fresh per call costs nothing worth caching.
///
/// `rust_stemmers::Stemmer::stem` expects lowercase input and does not lowercase for you (its own doc comment:
/// "the input is expected to be all lowercase"); this model's tokenizer already produces lowercase tokens
/// (`jinaai/jina-embeddings-v2-small-en`'s WordPiece vocabulary is uncased), and the reference itself
/// (`VocabResolver.resolve_tokens`, `SparseVectorConverter.clean_words`) never lowercases before stemming
/// either, so this function makes the same assumption rather than adding a normalization step the reference
/// does not have.
pub(super) fn stem(word: &str) -> String {
  Stemmer::create(Algorithm::English).stem(word).into_owned()
}

#[cfg(test)]
mod tests {
  use super::*;

  /// Pinned against a real run of the reference's own stemmer binding (`py_rust_stemmers.SnowballStemmer
  /// ("english").stem_word(...)`) in this session, so this is a measured cross-check rather than a guess at
  /// what Snowball English does: it produced exactly these outputs for the same inputs, including the
  /// well-known Porter/Snowball case where a plural's stem is not a real word ("berries" -> "berri").
  #[test]
  fn matches_the_reference_stemmer_on_measured_inputs() {
    assert_eq!(stem("fruitlessly"), "fruitless");
    assert_eq!(stem("running"), "run");
    assert_eq!(stem("bats"), "bat");
    assert_eq!(stem("baseball"), "basebal");
    assert_eq!(stem("berries"), "berri");
  }
}
