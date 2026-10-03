//! The reference's `clean_words` for an unresolved word: non-word characters become spaces, and each piece is
//! stemmed, filtered and capped at 40 characters, so `"9°"` hashes as `"9"`.

use super::Stopwords;
use super::is_bare_punctuation;
use super::is_special_token;
use super::stem;

/// `token_max_length` in `SparseVectorConverter.clean_words`.
const MAX_STEM_LENGTH: usize = 40;

/// An unrecognized word's surviving pieces, returned unstemmed because their consumers stem them themselves.
pub(super) fn resplit(word: &str, stopwords: &Stopwords) -> Vec<String> {
  word
    .chars()
    .map(|c| if is_word_or_space(c) { c } else { ' ' })
    .collect::<String>()
    .split_whitespace()
    .filter(|subword| survives(&stem(subword), stopwords))
    .map(str::to_string)
    .collect()
}

/// Python's `\w` under `re.UNICODE`, plus whitespace, which `remove_non_alphanumeric` also keeps.
fn is_word_or_space(c: char) -> bool {
  c.is_alphanumeric() || c == '_' || c.is_whitespace()
}

/// `clean_words`' survival test on the stemmed form: within the length cap and not unwanted.
fn survives(stemmed: &str, stopwords: &Stopwords) -> bool {
  stemmed.chars().count() <= MAX_STEM_LENGTH
    && !is_special_token(stemmed)
    && !stopwords.contains(stemmed)
    && !is_bare_punctuation(stemmed)
}

#[cfg(test)]
mod tests {
  use super::*;

  /// The reference's own worked example (`clean_words`'s docstring): a degree sign is neither a word character
  /// nor `P*`-category punctuation, so WordPiece never splits it from its digit, and `resplit` is what turns
  /// `"9°"` into the one subword its word characters spell.
  #[test]
  fn a_word_with_one_embedded_non_word_character_cleans_to_its_word_characters() {
    let stopwords = Stopwords::parse("");
    assert_eq!(resplit("9°", &stopwords), vec!["9".to_string()]);
  }

  /// A word built entirely from non-word characters — an ellipsis token, or a lone symbol such as the `code`
  /// fixture's own `<`/`>`/`=`/`|` — cleans to an empty string and splits into nothing: not one spurious survivor
  /// per character, zero.
  #[test]
  fn a_word_built_entirely_from_non_word_characters_yields_no_survivors() {
    let stopwords = Stopwords::parse("");
    assert!(resplit("...", &stopwords).is_empty());
    assert!(resplit("<", &stopwords).is_empty());
    assert!(resplit("=", &stopwords).is_empty());
  }

  /// A word with an embedded non-word character *between* two word-character runs splits into both, not one:
  /// `remove_non_alphanumeric` replaces the separator with whitespace rather than deleting it, so `"cat!dog"`
  /// cleans to `"cat dog"` and splits the way a real two-word phrase would.
  #[test]
  fn a_word_with_an_embedded_separator_splits_into_both_sides() {
    let stopwords = Stopwords::parse("");
    assert_eq!(
      resplit("cat!dog", &stopwords),
      vec!["cat".to_string(), "dog".to_string()]
    );
  }

  /// A surviving subword is still checked against the stopword list, stemmed first exactly as the reference
  /// checks it: `"ons"` stems to `"on"` (pinned against a real run of `rust_stemmers::Algorithm::English`, the
  /// same algorithm `stemmer::stem` calls), a stopword, so it is dropped even though the raw stopword list never
  /// contained `"ons"` itself.
  #[test]
  fn a_subword_is_dropped_when_its_own_stem_is_a_stopword() {
    let stopwords = Stopwords::parse("on\n");
    assert!(resplit("ons", &stopwords).is_empty());
  }

  /// A subword longer than the reference's own 40-character cap is dropped, checked against the stemmed form's
  /// own length exactly as `clean_words` checks it.
  #[test]
  fn a_subword_stemming_past_the_forty_character_cap_is_dropped() {
    let stopwords = Stopwords::parse("");
    let long = "a".repeat(41);
    assert!(resplit(&long, &stopwords).is_empty());
    let short = "a".repeat(40);
    assert_eq!(resplit(&short, &stopwords), vec![short]);
  }

  /// An ordinary alphanumeric word with nothing to clean round-trips unchanged — the shape every existing
  /// fixture's own unrecognized words take, so this fix must not move them.
  #[test]
  fn an_ordinary_word_with_nothing_to_clean_is_unchanged() {
    let stopwords = Stopwords::parse("");
    assert_eq!(resplit("xyzzy", &stopwords), vec!["xyzzy".to_string()]);
  }
}
