use super::*;

/// A small, hand-built vocabulary exercising all three resolution paths with real Snowball English output
/// (measured against the reference's own stemmer binding in this session), not fabricated stems:
/// - `"fruit"`, `"bat"`, `"berri"` are direct vocabulary entries, ids 1, 2, 3.
/// - `"xyzalias"` is a raw (unstemmed) alias key pointing at `"fruit"`; stemming it actually gives `"xyzalia"`
///   (a different string), so this only resolves if the *unstemmed* word is checked against the table.
/// - `"berri"` is also the real Snowball stem of `"berries"` (`stem("berries") == "berri"`), and is deliberately
///   both a direct vocabulary entry *and* an alias key for `"bat"`, to make the direct-hit-before-alias-table
///   order observable.
fn fixture() -> Vocab {
  Vocab::parse(
    r#"{
      "vocab": ["fruit", "bat", "berri"],
      "stem_mapping": {"xyzalias": "fruit", "berri": "bat"}
    }"#,
  )
  .unwrap()
}

/// Path 1: the word itself is a vocabulary entry.
#[test]
fn direct_hit_resolves_to_its_one_based_position() {
  let vocab = fixture();
  assert_eq!(vocab.resolve("fruit"), Some(1));
  assert_eq!(vocab.resolve("bat"), Some(2));
}

/// Order matters: `"berri"` is both a direct vocabulary entry (id 3) and an alias key for `"bat"` (id 2). The
/// reference checks the vocabulary before the alias table, so the direct entry wins; consulting the alias table
/// first would resolve this to `"bat"`'s id instead.
#[test]
fn a_direct_hit_wins_over_an_alias_table_entry_for_the_same_word() {
  let vocab = fixture();
  assert_eq!(vocab.resolve("berri"), Some(3));
}

/// Path 2: the raw, unstemmed word is itself a key in the shipped alias table. Real stemmer output for
/// `"xyzalias"` is `"xyzalia"` (measured with the reference's own stemmer binding in this session) — a
/// different string — so this only resolves if the unstemmed word is checked against the table before
/// re-stemming runs.
#[test]
fn shipped_alias_table_hits_on_the_unstemmed_word() {
  let vocab = fixture();
  assert_eq!(vocab.resolve("xyzalias"), Some(1));
}

/// Path 3: the word must be re-stemmed before the alias table has anything for it. `"berries"` is not itself a
/// vocabulary entry or alias key; the real Snowball English stemmer reduces it to `"berri"` (measured in this
/// session, the same well-known Porter/Snowball case as "berry"), which the table does carry.
#[test]
fn re_stemming_then_the_alias_table_resolves_an_inflected_word() {
  let vocab = fixture();
  assert_eq!(vocab.resolve("berries"), Some(2));
}

/// A word absent from the vocabulary, the alias table's raw keys, and the alias table under its own stem (the
/// real stemmer leaves it unchanged, so all three checks land on the same missing string).
#[test]
fn a_word_matching_none_of_the_three_is_unrecognized() {
  let vocab = fixture();
  assert_eq!(vocab.resolve("zzzznotaword"), None);
}

#[test]
fn parse_reads_the_documented_schema() {
  let vocab = Vocab::parse(r#"{"vocab": ["a", "b"], "stem_mapping": {}}"#).unwrap();
  assert_eq!(vocab.len(), 2);
  assert!(!vocab.is_empty());
  assert_eq!(vocab.resolve("a"), Some(1));
  assert_eq!(vocab.resolve("b"), Some(2));
}

/// A word repeated in the raw `vocab` list keeps its first position's id, and does not inflate `len()` past the
/// number of distinct words.
#[test]
fn a_repeated_word_keeps_its_first_position_and_is_not_double_counted() {
  let vocab = Vocab::parse(r#"{"vocab": ["a", "b", "a"], "stem_mapping": {}}"#).unwrap();
  assert_eq!(vocab.len(), 2);
  assert_eq!(vocab.resolve("a"), Some(1));
  assert_eq!(vocab.resolve("b"), Some(2));
}

/// A duplicate anywhere but the *last* slot is the shape that would climb an id past `len()` if ids were
/// assigned from the raw list position instead of the rank of each word's first appearance: `"a"` repeats at
/// position 1, pushing `"b"`'s own raw position to 2 and a position-based id to 3 — one past `len() == 2`.
/// Every id this vocabulary hands out must stay inside `1..=len()` regardless, since that is the range
/// `MiniCoilSparse::new`'s own row-count check assumes and `index_select` can safely gather from.
#[test]
fn a_duplicate_before_the_last_word_does_not_push_a_later_words_id_past_len() {
  let vocab = Vocab::parse(r#"{"vocab": ["a", "a", "b"], "stem_mapping": {}}"#).unwrap();
  assert_eq!(vocab.len(), 2);
  assert_eq!(vocab.resolve("a"), Some(1));
  assert_eq!(vocab.resolve("b"), Some(2));
}

/// An alias table entry naming a canonical word the vocabulary does not actually carry — data the file itself
/// is inconsistent about — resolves to nothing rather than panicking.
#[test]
fn an_alias_naming_an_absent_canonical_word_resolves_to_nothing() {
  let vocab =
    Vocab::parse(r#"{"vocab": ["fruit"], "stem_mapping": {"ghost": "nosuchword"}}"#).unwrap();
  assert_eq!(vocab.resolve("ghost"), None);
}

#[test]
fn malformed_json_is_a_config_error() {
  let err = Vocab::parse("not json").unwrap_err();
  assert!(
    matches!(err, crate::error::CanddingError::Config(_)),
    "{err}"
  );
}
