//! The single Snowball stemmer every resolution and hashing path in this catalog's lexical sparse heads shares.
//!
//! `minicoil` and `bm42` are each hardcoded to English: neither reference names a second language for the one
//! repository each ports (`fastembed.sparse.minicoil::_MODEL_TO_LANGUAGE` and
//! `fastembed.sparse.bm42::_MODEL_TO_LANGUAGE` each map their own one model id to `"english"`), so there is no
//! language to choose and nothing to configure here. Originally `minicoil`'s own private submodule; moved up
//! once `bm42` needed the identical stemmer rather than a second `Stemmer::create(Algorithm::English)` call
//! living beside it.

use rust_stemmers::Algorithm;
use rust_stemmers::Stemmer;

/// Reduces `word` to its Snowball English stem, the same algorithm both references' own stemmer bindings wrap:
/// `py_rust_stemmers` is a Python wrapper around the `rust_stemmers` crate this function calls, published under
/// that same name on crates.io. `Stemmer::create` is a cheap match over a handful of function pointers with no
/// allocation of its own, so building one fresh per call costs nothing worth caching.
///
/// `rust_stemmers::Stemmer::stem` expects lowercase input and does not lowercase for you (its own doc comment:
/// "the input is expected to be all lowercase"); both encoders this stemmer serves tokenize with an uncased
/// WordPiece vocabulary, and neither reference lowercases before stemming either
/// (`VocabResolver.resolve_tokens`/`SparseVectorConverter.clean_words` for minicoil,
/// `Bm42._stem_pair_tokens` for bm42), so this function makes the same assumption rather than adding a
/// normalization step neither reference has.
pub(crate) fn stem(word: &str) -> String {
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
