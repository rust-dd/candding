//! A parsed stopword list, one lowercase word per line — the on-disk shape every stopword file this catalog
//! reads shares, even though the words in them do not.
//!
//! `minicoil`'s own list (`stopwords.txt`, 743 bytes, fetched from `Qdrant/minicoil-v1`) and `bm42`'s own
//! (936 bytes, compiled into `models::sparse::bm42`) are two different files under two different git blob ids —
//! `bm42`'s is byte-for-byte the file `Qdrant/bm25` publishes too, `minicoil`'s is not — so a port cannot assume
//! one shared stopword resource covers every lexical sparse head in this catalog. What the two heads do share is
//! this parser and this type, originally `minicoil`'s own private submodule and moved up once `bm42` needed the
//! identical one-word-per-line format read into the identical membership check, rather than a second `HashSet`
//! wrapper living beside it. A stopword is not resolved against either head's own vocabulary or hash: both
//! references drop it before any resolution step runs, so this type exists independently of `vocab::Vocab`
//! rather than as a field on it.

use std::collections::HashSet;

/// A parsed stopword list: one lowercase word per line, membership checked by exact string match.
#[derive(Debug)]
pub struct Stopwords(HashSet<String>);

impl Stopwords {
  /// Parses a stopword file's own format: one word per line. Blank lines and surrounding whitespace are
  /// tolerated rather than trusted — both real files measured against this parser have neither — but nothing
  /// about the format guarantees a future revision keeps it that way, and tolerating them costs nothing a
  /// well-formed file would notice.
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

  /// A real excerpt of `Qdrant/minicoil-v1`'s own `stopwords.txt` (fetched and read in Phase 3c), including
  /// the two words its own README's worked query example names as removed: `"in"` and `"a"` in `"bat in a
  /// cave"`.
  #[test]
  fn parses_a_real_excerpt_of_minicoils_own_stopwords_file() {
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
