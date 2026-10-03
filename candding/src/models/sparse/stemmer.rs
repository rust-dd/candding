//! The Snowball English stemmer the lexical sparse heads share; each reference maps its model to English.

use rust_stemmers::Algorithm;
use rust_stemmers::Stemmer;

/// Snowball English stem via `rust_stemmers`, the crate `py_rust_stemmers` wraps; building one per call is free.
/// Expects lowercase input; neither reference lowercases before stemming either.
pub(crate) fn stem(word: &str) -> String {
  Stemmer::create(Algorithm::English).stem(word).into_owned()
}

#[cfg(test)]
mod tests {
  use super::*;

  /// Outputs of the reference's `py_rust_stemmers.SnowballStemmer("english").stem_word`, "berries" -> "berri"
  /// among them.
  #[test]
  fn matches_the_reference_stemmer_on_measured_inputs() {
    assert_eq!(stem("fruitlessly"), "fruitless");
    assert_eq!(stem("running"), "run");
    assert_eq!(stem("bats"), "bat");
    assert_eq!(stem("baseball"), "basebal");
    assert_eq!(stem("berries"), "berri");
  }
}
