//! The Unicode general-category punctuation check shared by `minicoil` and `bm25`: `fastembed.common.utils.
//! get_all_punctuation()` builds the set of every codepoint whose category starts with `P` once, on the Python
//! side, and tests membership against it; this checks the category directly instead; the two are the same test.
//!
//! Originally `minicoil::pooling`'s own private function, written for that milestone's `SparseVectorConverter.
//! clean_words` port. `bm25`'s own `_stem` runs the identical check (`token in self.punctuation`, `bm25.py:243`,
//! `self.punctuation = set(get_all_punctuation())`, `bm25.py:127`) over its own already-tokenized input, so this
//! moved up rather than gaining a second copy — the same reasoning that already moved `words`, `stemmer`,
//! `stopwords` and `hash` here for `bm42`. `bm42` itself does **not** use this: its own `is_ascii_punctuation`
//! (`bm42::pooling`) checks membership in Python's 32-character `string.punctuation` instead, a real, measured,
//! narrower reference behaviour documented on that function directly, not an oversight this module would fix.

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
