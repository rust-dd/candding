//! The model's own stopword list, from `stopwords.txt`.
//!
//! This file is not the list `Qdrant/bm25` and `Qdrant/all_miniLM_L6_v2_with_attentions` share (a different,
//! 936-byte file under a different git blob id): minicoil ships its own, 743 bytes, so a port cannot assume one
//! shared stopword resource covers every Qdrant sparse model. A stopword is not resolved against the
//! vocabulary at all — the reference (`VocabResolver.resolve_tokens`) treats it as unrecognized before either
//! the direct-hit or alias-table checks run — so this list exists independently of `vocab::Vocab` rather than
//! as a field on it.

use std::collections::HashSet;

/// A parsed stopword list: one lowercase word per line, membership checked by exact string match.
#[derive(Debug)]
pub struct Stopwords(HashSet<String>);

impl Stopwords {
  /// Parses `stopwords.txt`'s own format: one word per line. Blank lines and surrounding whitespace are
  /// tolerated rather than trusted — the real file has neither (measured in this session: 153 lines, no blank
  /// line, every line pure lowercase ASCII), but nothing about the format guarantees a future revision keeps it
  /// that way, and tolerating them costs nothing a well-formed file would notice.
  pub fn parse(text: &str) -> Self {
    Self(
      text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(str::to_string)
        .collect(),
    )
  }

  pub fn contains(&self, word: &str) -> bool {
    self.0.contains(word)
  }

  pub fn len(&self) -> usize {
    self.0.len()
  }

  pub fn is_empty(&self) -> bool {
    self.0.is_empty()
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn parses_one_word_per_line() {
    let stopwords = Stopwords::parse("the\na\nin\n");
    assert_eq!(stopwords.len(), 3);
    assert!(stopwords.contains("the"));
    assert!(stopwords.contains("a"));
    assert!(stopwords.contains("in"));
    assert!(!stopwords.contains("fruit"));
  }

  /// A real excerpt of `Qdrant/minicoil-v1`'s own `stopwords.txt` (fetched and read in this session), including
  /// the two words its own README's worked query example names as removed: `"in"` and `"a"` in `"bat in a
  /// cave"`.
  #[test]
  fn parses_a_real_excerpt_of_the_models_stopwords_file() {
    let stopwords = Stopwords::parse("i\nme\nmy\nin\na\nthe\nwon\nwouldn\n");
    assert!(stopwords.contains("in"));
    assert!(stopwords.contains("a"));
    assert_eq!(stopwords.len(), 8);
  }

  #[test]
  fn blank_lines_and_surrounding_whitespace_are_ignored() {
    let stopwords = Stopwords::parse("the\n\n  a  \n\nin\n");
    assert_eq!(stopwords.len(), 3);
    assert!(stopwords.contains("a"));
  }

  #[test]
  fn an_empty_file_has_no_stopwords() {
    assert!(Stopwords::parse("").is_empty());
  }
}
