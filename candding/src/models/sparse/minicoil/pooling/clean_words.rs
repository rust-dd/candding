//! `SparseVectorConverter.clean_words`'s own treatment of a word `pool_row` could not resolve against the
//! vocabulary: never hashed under its own raw text alone, because a reconstructed word can carry characters a
//! stemmer was never built to see.
//!
//! `is_special_token`/`stopwords.contains`/`is_bare_punctuation` in the parent module already remove a whole
//! word that is exactly one special token, one stopword or one punctuation character before vocabulary
//! resolution ever runs — `pool_row`'s own approved simplification of the reference's two-stage filtering
//! (`phase-3c-facts.md` §3.3 point 3) for that one case. What survives past that point can still need cleaning
//! for two reasons the single-character check cannot catch: a word built entirely from *multi*-character
//! punctuation or symbols (WordPiece rarely produces one, since its own pre-tokenizer already isolates a
//! punctuation run into single characters, but the `code` fixture's `<`, `>`, `=` and `|` tokens show this is not
//! only a theoretical case — none of those four is a `P*`-category character, so `is_bare_punctuation` never
//! catches any of them either), and a word that merely carries one non-word character alongside real letters or
//! digits — the reference's own `clean_words` docstring gives `"9°"` as its worked example, a degree sign that is
//! neither a `\w` character nor `P*`-category punctuation, so WordPiece leaves it glued to its digit instead of
//! splitting on it.
//!
//! `SparseVectorConverter.clean_words` (`fastembed/sparse/utils/sparse_vectors_converter.py:106-124`, read in
//! full at GitHub commit `cc4d101828eb9ec1f9c68f42716f8a85b114e41e` rather than inferred) answers both cases the
//! same way: replace every character that is not a Unicode word character, an underscore or whitespace with a
//! space (`fastembed.common.utils.remove_non_alphanumeric`'s own `re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)`
//! — Python's `\w` under the Unicode flag, which is alphanumeric-or-underscore), split the result on whitespace,
//! then stem and filter each piece exactly like a whole word above this module already is, plus a cap on the
//! stemmed form's own length the reference calls `token_max_length` and defaults to 40. A word built entirely
//! from punctuation or symbols cleans to an empty string and splits into nothing, contributing no index and no
//! `doc_len` count at all; `"9°"` cleans to `"9"`, one surviving subword hashed and counted under that shorter
//! spelling rather than under `"9°"` itself.

use super::Stopwords;
use super::is_bare_punctuation;
use super::is_special_token;
use super::stem;

/// `token_max_length` in `SparseVectorConverter.clean_words` — a stemmed subword longer than this is dropped
/// rather than hashed, matching the reference's own default exactly.
const MAX_STEM_LENGTH: usize = 40;

/// One unrecognized word's surviving subwords, cleaned, split and filtered exactly as `clean_words` does it, but
/// returned **unstemmed**: `pool_row`'s own grouping key and `index::hashed_index` both stem their input
/// themselves, and `UnrecognizedGroup`'s own doc already explains why a representative surface form is kept
/// unstemmed rather than handed a value already run through the stemmer once — stemming a word this function had
/// already stemmed is not assumed to be a no-op. Every subword below is therefore stemmed once, internally,
/// purely to decide whether it survives the filter, and handed back in its pre-stem form either way; a caller
/// that goes on to stem a surviving subword is stemming the same original text this function did, not this
/// function's own output.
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

/// Python's `\w` under `re.UNICODE`: an alphanumeric character (`str.isalnum()`) or underscore.
/// `remove_non_alphanumeric` leaves these and whitespace alone and blanks everything else, which is why a
/// caller building the string this splits on must preserve whitespace too rather than only word characters.
fn is_word_or_space(c: char) -> bool {
  c.is_alphanumeric() || c == '_' || c.is_whitespace()
}

/// `len(stemmed_subword) <= token_max_length and stemmed_subword not in self.unwanted_tokens`, `clean_words`'s
/// own survival test, checked against the *stemmed* form exactly as the reference checks it — `unwanted_tokens`
/// is punctuation union the five specials union the stopword list, tested here as the same three predicates
/// `pool_row` already applies to a whole word above this module, plus the reference's own 40-character cap.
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
