//! Per-row pooling: words are rebuilt and averaged in host memory first, so the only gather selects one `(512, 4)`
//! slice per distinct word in the row (64 MiB at most), never a `(batch, seq, 512, 4)` tensor (512 MiB at 8 × 8192).

mod clean_words;
mod gather;

use std::collections::HashMap;

use candle_core::Tensor;

use super::index;
use super::term_frequency;
use super::vocab::Vocab;
use crate::error::Result;
use crate::models::sparse::punctuation::is_bare_punctuation;
use crate::models::sparse::stemmer::stem;
use crate::models::sparse::stopwords::Stopwords;
use crate::models::sparse::words;
use crate::sparse::SparseEmbedding;

/// The five BERT specials, removed as words with punctuation and stopwords as the reference's `clean_words` does,
/// so the `[CLS]` and `[SEP]` every row carries never reach the unrecognized-word hash.
const SPECIAL_TOKENS: [&str; 5] = ["[CLS]", "[SEP]", "[PAD]", "[UNK]", "[MASK]"];

fn is_special_token(text: &str) -> bool {
  SPECIAL_TOKENS.contains(&text)
}

/// An unrecognized subword's identity for grouping repeats: the *stem*, not the raw surface text, because
/// `index::hashed_index` hashes the stem — two surface forms sharing a stem land at the same output index
/// regardless of how this function groups them, so counting them apart would produce two term-frequency values
/// for one index and let `SparseEmbedding::from_pairs`'s max-fold pick between them arbitrarily. This merges
/// across whole unrecognized words too, not only within one: two of `clean_words::resplit`'s own survivors from
/// different original words, or two survivors of the *same* re-split word, land in the same group whenever they
/// share a stem. `representative` keeps one original (unstemmed) survivor to hand to `hashed_index`, which stems
/// internally; stemming the already-stemmed key a second time is not assumed to be a no-op.
struct UnrecognizedGroup {
  representative: String,
  word_count: u32,
}

/// One `(hash index, term-frequency weight)` pair per distinct unrecognized stem, never a four-wide block, since an
/// unrecognized word never reaches the per-word matrix.
fn unrecognized_pairs(
  groups: &HashMap<String, UnrecognizedGroup>,
  doc_len: u32,
  uniform_weight: bool,
) -> Vec<(u32, f32)> {
  groups
    .values()
    .map(|group| {
      let tf = if uniform_weight {
        1.0
      } else {
        term_frequency::saturation(group.word_count, doc_len)
      };
      (index::hashed_index(&group.representative), tf)
    })
    .collect()
}

/// One row's computation: rebuild words, drop specials and stopwords, resolve each against `vocab`, gather, project,
/// `tanh` and normalize the known ones, and re-split and hash the rest; `uniform_weight` sets every term weight to
/// the query's 1.0. Negative components stay, as in the reference; only an exact zero is dropped.
pub(super) fn pool_row(
  hidden_row: &[Vec<f32>],
  ids_row: &[u32],
  token_text: &[String],
  vocab: &Vocab,
  stopwords: &Stopwords,
  matrix: &Tensor,
  uniform_weight: bool,
) -> Result<SparseEmbedding> {
  let hidden_size = matrix.dims()[1];
  let texts: Vec<String> = ids_row
    .iter()
    .map(|&id| token_text.get(id as usize).cloned().unwrap_or_default())
    .collect();
  let mut recognized: HashMap<u32, gather::RecognizedGroup> = HashMap::new();
  let mut unrecognized: HashMap<String, UnrecognizedGroup> = HashMap::new();
  let mut doc_len: u32 = 0;
  for word in words::reconstruct(&texts) {
    if is_special_token(&word.text)
      || stopwords.contains(&word.text)
      || is_bare_punctuation(&word.text)
    {
      continue;
    }
    match vocab.resolve(&word.text) {
      Some(word_id) => {
        doc_len += 1;
        let group = recognized
          .entry(word_id)
          .or_insert_with(|| gather::RecognizedGroup::new(hidden_size));
        for position in word.tokens {
          group.add_token(&hidden_row[position]);
        }
        group.word_count += 1;
      }
      None => {
        for subword in clean_words::resplit(&word.text, stopwords) {
          doc_len += 1;
          let stem = stem(&subword);
          unrecognized
            .entry(stem)
            .or_insert_with(move || UnrecognizedGroup {
              representative: subword,
              word_count: 0,
            })
            .word_count += 1;
        }
      }
    }
  }
  let mut pairs = gather::pairs(&recognized, matrix, doc_len, uniform_weight)?;
  pairs.extend(unrecognized_pairs(&unrecognized, doc_len, uniform_weight));
  Ok(SparseEmbedding::from_pairs(pairs))
}
