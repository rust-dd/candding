//! Rejoining WordPiece sub-tokens into whole words.
//!
//! Shared by `minicoil` and `bm42`: both read the reconstructed word's own surface text before either resolves
//! it against a vocabulary (`minicoil`) or stems and hashes it directly (`bm42`), and both encoders tokenize with
//! WordPiece, so one rejoining rule covers both rather than each head carrying its own copy. Originally
//! `minicoil`'s own submodule; moved up once `bm42` needed the identical reconstruction
//! (`fastembed.sparse.bm42.Bm42._reconstruct_bpe` and `fastembed.sparse.utils.vocab_resolver.VocabResolver.
//! _reconstruct_bpe` are themselves two independent copies of the same rule in the reference, which is exactly
//! the duplication a shared module here avoids). WordPiece marks a token that continues the previous word with a
//! `##` prefix; anything else starts a new word. This is specific to WordPiece — every encoder either head runs
//! today (`jinaai/jina-embeddings-v2-small-en`, `sentence-transformers/all-MiniLM-L6-v2`) uses it — not a general
//! subword convention, which is why the marker is hardcoded here rather than read from configuration.

use std::ops::Range;

const CONTINUATION_PREFIX: &str = "##";

/// A whole word reconstructed from one or more consecutive tokens, keeping the span of token positions it came
/// from. A caller reducing per-token data (a hidden state, an attention weight) into one value per word needs
/// exactly this span to know which positions to fold, without re-deriving it from the reconstructed text a
/// second time.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Word {
  pub text: String,
  pub tokens: Range<usize>,
}

/// Rejoins `tokens` into whole words. A token starting with `##` is stripped of the marker and appended to the
/// word already in progress — the last entry pushed, since nothing else can be "in progress" once a
/// non-continuation token has started a new one; any other token starts a new word outright.
///
/// A `##`-prefixed token with no word yet to continue is not something a real WordPiece tokenizer produces (it
/// always emits a non-continuation token first), but this function does not assume that can never happen: such
/// a token starts its own word, marker stripped, rather than panicking on a word that does not exist yet.
pub fn reconstruct(tokens: &[String]) -> Vec<Word> {
  let mut words: Vec<Word> = Vec::new();
  for (index, token) in tokens.iter().enumerate() {
    match token.strip_prefix(CONTINUATION_PREFIX) {
      Some(continuation) if !words.is_empty() => {
        let word = words.last_mut().expect("just checked words is not empty");
        word.text.push_str(continuation);
        word.tokens.end = index + 1;
      }
      Some(continuation) => words.push(Word {
        text: continuation.to_string(),
        tokens: index..index + 1,
      }),
      None => words.push(Word {
        text: token.clone(),
        tokens: index..index + 1,
      }),
    }
  }
  words
}

#[cfg(test)]
mod tests;
