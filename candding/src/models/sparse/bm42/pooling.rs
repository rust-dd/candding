//! Per-row scoring: reconstructed words and their already-pooled attention weight — already zero at a padded
//! position via the softmax's own masking floor, not a separate multiply this module or its caller performs —
//! to a finished `SparseEmbedding`. Nothing here owns a model or touches a tensor; `head::Bm42Sparse` hands this module plain
//! `Vec<f32>`/`Vec<u32>` slices, which is what lets the tests below drive it without a loaded checkpoint.
//!
//! **This head's own filter is not `minicoil`'s, and the difference is not cosmetic.** `Bm42._filter_pair_tokens`
//! (`fastembed/sparse/bm42.py:161-167`) drops a reconstructed whole word that is a stopword or that is `in
//! self.punctuation`, where `self.punctuation = set(string.punctuation)` (`bm42.py:136`) — Python's own 32 ASCII
//! punctuation characters, `!"#$%&'()*+,-./:;<=>?@[\]^_\`{|}~`, each a one-character set member, so the check can
//! only ever match a word that is *exactly* one of those 32 characters. `minicoil`'s own equivalent
//! (`SparseVectorConverter`'s `unwanted_tokens`, read in `.superpowers/sdd/phase-3c-facts.md` §3.3 point 3) is
//! `unicodedata.category(...).startswith("P")` — every Unicode general-category punctuation codepoint, thousands
//! of them, not 32 — and, past that first check, `minicoil` re-splits a word it could not resolve
//! (`clean_words`/`minicoil::pooling::clean_words::resplit`) into its word-character pieces, so `"9°"` or
//! `"cat!dog"` still contribute something. `bm42` has no resplit step at all: `_filter_pair_tokens` is the only
//! filter a reconstructed word passes through, so a word that merely *contains* punctuation alongside real
//! letters — `"cat!dog"`, `"9°"` — survives whole, embedded punctuation and all, stemmed and hashed exactly as
//! typed. This is measured, not assumed: `fastembed/sparse/bm42.py` was read in full at the same GitHub commit
//! the milestone's facts file cites, and it defines no `remove_non_alphanumeric` call, no re-split and no
//! `token_max_length` cap anywhere in its own document path.
//!
//! Word rejoining (`super::super::words`), stemming (`super::super::stemmer`) and the plain, unshifted hash
//! (`super::super::hash::bm25_hash`) are exactly the machinery `minicoil` already carries, reused rather than
//! reimplemented; only the filter and the scoring formula below are this head's own.

use std::collections::HashMap;

use super::super::hash::bm25_hash;
use super::super::stemmer::stem;
use super::super::stopwords::Stopwords;
use super::super::words;
use crate::sparse::SparseEmbedding;

/// `Bm42`'s own `alpha` constructor default (`bm42.py`'s own `__init__`, `alpha: float = 0.5`); fastembed's
/// catalog record for this exact model never overrides it, so this crate has no other value to read it from.
const ALPHA: f32 = 0.5;

const SPECIAL_TOKENS: [&str; 5] = ["[CLS]", "[SEP]", "[PAD]", "[UNK]", "[MASK]"];

fn is_special_token(word: &str) -> bool {
  SPECIAL_TOKENS.contains(&word)
}

/// Python's `string.punctuation`, the exact 32 ASCII characters, in the library's own declared order. Kept as a
/// literal string checked by `contains(char)` rather than a `HashSet`: 32 short entries make a linear scan over
/// a `&str` at least as fast as hashing, with no allocation to build the set at all.
const ASCII_PUNCTUATION: &str = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";

/// True only when `word` is exactly one of the 32 ASCII punctuation characters — `bm42.py`'s own `token in
/// self.punctuation`, where `self.punctuation` is a set of one-character strings, so membership can never match
/// a longer word regardless of what it contains.
fn is_ascii_punctuation(word: &str) -> bool {
  let mut chars = word.chars();
  match (chars.next(), chars.next()) {
    (Some(only), None) => ASCII_PUNCTUATION.contains(only),
    _ => false,
  }
}

/// `_filter_pair_tokens`'s own drop condition, plus the special-token drop `_reconstruct_bpe` applies one call
/// earlier in the reference (`bm42.py:196-198`) — folded into this whole-word reconstruction's own loop here
/// instead, since a special token is always its own single-token word regardless of which step names it unfit.
fn is_dropped(word: &str, stopwords: &Stopwords) -> bool {
  is_special_token(word) || stopwords.contains(word) || is_ascii_punctuation(word)
}

/// One document row. `pooled` is the last layer's CLS-attention weight for every input position, already
/// averaged over heads and already zero at a padded position — `AttentionMask::padding`'s own softmax floor
/// inside `forward_with_attention`, not a masking step `head::Bm42Sparse::pooled_attention` itself performs (see
/// that method's own doc comment); `ids` and `token_text` reconstruct the same row's whole words. Reconstruction
/// runs over every position, specials
/// included, because `words::reconstruct` does not know which tokens are special; `is_dropped` is what removes
/// them, exactly the way `minicoil::pooling::pool_row` removes its own row's `[CLS]`/`[SEP]`/`[PAD]` by name
/// rather than relying on their attention weight happening to be zero.
///
/// A survivor's weight is the sum of `pooled` over its own token span (`_aggregate_weights`'s own plain sum, not
/// a mean), then folded into `max_weight` by the word's own stem, keeping the maximum across every surviving
/// word that shares one — `bm42.py`'s own `max_token_weight[token] = max(max_token_weight.get(token, 0),
/// weight)`, safe to seed at `0.0` here because a summed attention weight is never negative. Only after every
/// word in the row has been folded is each surviving stem rescored, `ln(1 + value) ^ alpha`, and hashed —
/// `_rescore_vector`'s own order, rescoring the folded maximum rather than folding already-rescored values.
pub(super) fn pool_row(
  pooled: &[f32],
  ids: &[u32],
  token_text: &[String],
  stopwords: &Stopwords,
) -> SparseEmbedding {
  let texts: Vec<String> = ids
    .iter()
    .map(|&id| token_text.get(id as usize).cloned().unwrap_or_default())
    .collect();
  let mut max_weight: HashMap<String, f32> = HashMap::new();
  for word in words::reconstruct(&texts) {
    if is_dropped(&word.text, stopwords) {
      continue;
    }
    let weight: f32 = word.tokens.clone().map(|position| pooled[position]).sum();
    let stemmed = stem(&word.text);
    let entry = max_weight.entry(stemmed).or_insert(0.0);
    if weight > *entry {
      *entry = weight;
    }
  }
  SparseEmbedding::from_pairs(
    max_weight
      .into_iter()
      .map(|(stemmed, weight)| (bm25_hash(&stemmed), (1.0 + weight).ln().powf(ALPHA))),
  )
}

/// The query path: `Bm42.query_embed` (`bm42.py:330-349`) never runs the encoder at all, so this takes no
/// attention weight — only `ids` and `token_text`, reconstructed and filtered exactly like `pool_row`, then
/// every *unique* surviving stem hashed at a flat weight of `1.0` (`_query_rehash`, a dict keyed by hash, so a
/// stem repeated in one query still contributes one entry, not one per occurrence).
pub(super) fn pool_query_row(
  ids: &[u32],
  token_text: &[String],
  stopwords: &Stopwords,
) -> SparseEmbedding {
  let texts: Vec<String> = ids
    .iter()
    .map(|&id| token_text.get(id as usize).cloned().unwrap_or_default())
    .collect();
  let pairs = words::reconstruct(&texts)
    .into_iter()
    .filter(|word| !is_dropped(&word.text, stopwords))
    .map(|word| (bm25_hash(&stem(&word.text)), 1.0f32));
  SparseEmbedding::from_pairs(pairs)
}

#[cfg(test)]
mod tests;
