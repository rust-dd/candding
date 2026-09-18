//! The model's own private word vocabulary and its stem alias table, both read from one JSON file.
//!
//! `minicoil.triplet.model.vocab` is not the encoder's tokenizer vocabulary: it is a second, smaller vocabulary
//! minicoil resolves whole words against after `words::reconstruct` rejoins them, so that a word's dense output
//! index depends on which of this model's own concepts it was trained with, not on subword-tokenizer ids.

use std::collections::HashMap;

use serde::Deserialize;

use crate::error::Result;
use crate::models::sparse::stemmer::stem;

/// The on-disk schema of `minicoil.triplet.model.vocab`: `vocab` is the ordered word list (a word's position
/// plus one is its id — the reference's own loader does the same `+ 1`,
/// `VocabResolver.load_json_vocab: self.vocab = {word: idx + 1 for idx, word in enumerate(self.words)}`,
/// reserving id 0 for "unrecognized"), and `stem_mapping` is a pre-built alias table from some other surface
/// form to one of `vocab`'s own entries, shipped by the model rather than derived at load time.
#[derive(Deserialize)]
struct Schema {
  vocab: Vec<String>,
  stem_mapping: HashMap<String, String>,
}

/// A resolved vocabulary: a fast lookup from word to its one-based id, and the shipped stem alias table. Built
/// once per loaded model and consulted once per reconstructed word.
#[derive(Debug)]
pub struct Vocab {
  word_ids: HashMap<String, u32>,
  stem_mapping: HashMap<String, String>,
  len: usize,
}

impl Vocab {
  /// Parses the JSON `minicoil.triplet.model.vocab` ships. A word repeated in `vocab` keeps its first
  /// position's id; `len()` counts distinct words, not raw list entries, for the same reason. Ids are assigned
  /// by the rank of each word's first appearance among *distinct* words, not by its raw list position: the two
  /// coincide whenever the list has no repeats, which is the only shape the real file has ever been measured to
  /// have, but assigning from the raw position instead would let a repeated word anywhere but the last slot
  /// hand out an id past `len()` (`["a", "a", "b"]` would resolve `"b"` to id 3 while `len()` reports 2), which
  /// `MiniCoilSparse::new`'s own `dims[0] == len() + 1` check would not catch, and `index_select` would then
  /// gather a row past the matrix's own end. Assigning by distinct-appearance rank keeps every id inside
  /// `1..=len()` by construction, so no later gather can ever reach past the matrix regardless of what the file
  /// contains.
  pub fn parse(json: &str) -> Result<Self> {
    let schema: Schema = serde_json::from_str(json)?;
    let mut word_ids = HashMap::with_capacity(schema.vocab.len());
    let mut next_id = 1u32;
    for word in schema.vocab {
      word_ids.entry(word).or_insert_with(|| {
        let id = next_id;
        next_id += 1;
        id
      });
    }
    Ok(Self {
      len: word_ids.len(),
      word_ids,
      stem_mapping: schema.stem_mapping,
    })
  }

  /// Number of distinct words this vocabulary recognizes, not counting the reserved "unrecognized" id 0.
  pub fn len(&self) -> usize {
    self.len
  }

  pub fn is_empty(&self) -> bool {
    self.len == 0
  }

  /// Resolves `word` to its one-based id, in the reference's own order
  /// (`VocabResolver.resolve_tokens`'s non-stopword branches): a direct hit in the vocabulary first, then
  /// `word` itself as a key in the shipped alias table, then `word` re-stemmed and checked against the alias
  /// table again. A word reaching none of the three is unrecognized.
  ///
  /// The second step exists because the alias table's keys are themselves stems, and a word already in
  /// stemmed form can match one directly, sparing a stemmer call the reference itself skips in exactly that
  /// case; the third step is what actually normalizes an inflected word the vocabulary and the table's raw keys
  /// both miss. Trying the direct hit before the raw alias lookup matters whenever a word is both a vocabulary
  /// entry and (coincidentally) an alias key for a *different* canonical word: the reference resolves that word
  /// to itself, not to the alias, because it checks the vocabulary first.
  ///
  /// An alias naming a canonical word absent from the vocabulary — a malformed or hand-edited file — resolves
  /// to nothing rather than panicking; there is no better answer for data the file itself is inconsistent
  /// about.
  pub fn resolve(&self, word: &str) -> Option<u32> {
    if let Some(&id) = self.word_ids.get(word) {
      return Some(id);
    }
    if let Some(canonical) = self.stem_mapping.get(word) {
      return self.word_ids.get(canonical).copied();
    }
    let stemmed = stem(word);
    self
      .stem_mapping
      .get(&stemmed)
      .and_then(|canonical| self.word_ids.get(canonical).copied())
  }
}

#[cfg(test)]
mod tests;
