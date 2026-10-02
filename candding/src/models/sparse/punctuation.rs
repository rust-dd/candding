//! The Unicode punctuation check that miniCOIL and BM25 share: a word is punctuation when it is one codepoint whose
//! general category starts with `P`. BM42 checks Python's 32 ASCII characters instead, in `bm42::pooling`.

/// True only when `word` is exactly one Unicode codepoint whose general category starts with `P` (`Pc`, `Pd`,
/// `Pe`, `Pf`, `Pi`, `Po`, `Ps`). Both references' own check only ever matches a single-character string —
/// `unwanted_tokens`'s punctuation half (`minicoil`) and `self.punctuation` (`bm25`) are each a set built from
/// `get_all_punctuation()`, one-character strings — which is why the whole input is required to be exactly one
/// `char` here rather than merely containing one.
pub(crate) fn is_bare_punctuation(word: &str) -> bool {
  let mut chars = word.chars();
  let Some(only) = chars.next() else {
    return false;
  };
  if chars.next().is_some() {
    return false;
  }
  matches!(
    unicode_general_category::get_general_category(only),
    unicode_general_category::GeneralCategory::ConnectorPunctuation
      | unicode_general_category::GeneralCategory::DashPunctuation
      | unicode_general_category::GeneralCategory::ClosePunctuation
      | unicode_general_category::GeneralCategory::FinalPunctuation
      | unicode_general_category::GeneralCategory::InitialPunctuation
      | unicode_general_category::GeneralCategory::OtherPunctuation
      | unicode_general_category::GeneralCategory::OpenPunctuation
  )
}

#[cfg(test)]
mod tests {
  use super::*;

  /// WordPiece isolates a sentence-ending period as its own token; a bare `Po` (other punctuation) character is
  /// the most common real-world case either caller hits.
  #[test]
  fn a_bare_period_is_punctuation() {
    assert!(is_bare_punctuation("."));
  }

  /// `_` is `Pc` (connector punctuation) — the one codepoint that is simultaneously Unicode-`\w` and
  /// punctuation-category, confirmed empirically in this milestone's own report against a real Python
  /// `unicodedata` sweep: it is the only member of that intersection. `bm25`'s own tokenizer therefore can
  /// produce a punctuation-dropped token only for this one character, never for any other, since every other
  /// non-word character is already blanked to whitespace before a token is ever formed.
  #[test]
  fn a_bare_underscore_is_punctuation() {
    assert!(is_bare_punctuation("_"));
  }

  #[test]
  fn an_ordinary_letter_is_not_punctuation() {
    assert!(!is_bare_punctuation("a"));
    assert!(!is_bare_punctuation("9"));
  }

  /// The single-`char` requirement, not "contains a punctuation character": a multi-character word that merely
  /// starts with one is not bare punctuation, unlike `minicoil::pooling::clean_words::resplit`'s own re-split
  /// step, which exists precisely because this function does not look inside a longer word.
  #[test]
  fn a_multi_character_word_is_never_bare_punctuation_even_if_it_starts_with_one() {
    assert!(!is_bare_punctuation(".."));
    assert!(!is_bare_punctuation(".a"));
    assert!(!is_bare_punctuation(""));
  }

  /// A symbol codepoint (`Sm`/`Sk`/`So`, not `P*`) is not punctuation by this check, matching the reference's own
  /// category-prefix test exactly: `unicodedata.category("<").startswith("P")` is `False` in a real Python
  /// session (category `Sm`, math symbol).
  #[test]
  fn a_math_symbol_is_not_punctuation() {
    assert!(!is_bare_punctuation("<"));
    assert!(!is_bare_punctuation("="));
  }
}
