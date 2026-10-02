//! Encoding a (query, document) pair as one sequence with two segments, and the per-checkpoint truncation policy
//! a pair that overflows the model's own budget needs — the tokenizer-side half of the fourth output kind
//! (`crate::rerank`). Split out of `tokenizer.rs` to keep that file under the house 300-line cap, the same
//! reason `special_tokens.rs` already is.
//!
//! **The gap this file fills is a missing entry point, not a missing capability.** Confirmed directly against
//! this workspace's own vendored `tokenizers` crate source (`~/.cargo/registry/.../tokenizers-0.23.2/src/
//! tokenizer/mod.rs`, the version `candding` itself depends on — `candle-core` alone pulls in a second, older
//! 0.22.2 copy as a transitive dependency, not what this file compiles against, though the same finding holds
//! for both): `EncodeInput<'s>` is `Single(InputSequence)` or `Dual(InputSequence, InputSequence)`, and `impl<I1,
//! I2> From<(I1, I2)> for EncodeInput<'s>` means `Tokenizer::encode((query, document), true)` already builds a
//! real two-segment encoding, complete with the published `tokenizer.json`'s own post-processor choosing the
//! special-token layout and `type_ids` for a pair — nothing in this file reimplements that part.

use candle_core::Device;
use tokenizers::Encoding;
use tokenizers::PostProcessor;
use tokenizers::Tokenizer;
use tokenizers::TruncationDirection;
use tokenizers::pad_encodings;

use super::EncodedBatch;
use super::TextTokenizer;
use super::added_tokens;
use super::encodings_to_batch;
use super::real_tokens;
use super::tokenizer_error;
use super::too_small;
use crate::error::CanddingError;
use crate::error::Result;

/// How a pair too long for the model's own `max_length` is cut down to fit — the third of the three
/// per-checkpoint facts `.superpowers/sdd/phase-5-facts.md` measures Phase 5a's four checkpoints
/// disagreeing on (see `registry::rerank::RerankEntry::input`'s own doc for the measured citations).
/// Read by `encode_pair` below, never assumed: this project has already shipped a convention as a crate-wide
/// rule and had to make it data twice (`multi_vector::MultiVectorEntry::keeps_cls_row`, then
/// `score_reduction`/`masked_document_row_fill`) — this is the third time the same class of mistake was
/// possible, and the reason a pair is never truncated by anything other than the policy its own caller passes in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum PairTruncationPolicy {
  /// The tokenizer's own default pair-truncation strategy, with no explicit override: alternately remove one
  /// token from whichever side (query or document) is currently longer, until the pair fits. Measured live for
  /// `cross-encoder/ms-marco-MiniLM-L6-v2` (`.superpowers/sdd/phase-5-facts.md` §1.3): an artificially long query
  /// and document, 400 real tokens each, truncated to 30 query and 31 document tokens against a 64-token budget
  /// (61 real tokens once `[CLS]` and two `[SEP]`s are reserved) — a near-even split, neither side preserved.
  LongestFirst,
  /// The query is tokenized and truncated on its own first, to three quarters of `max_length`; only the document
  /// is ever truncated after that, in a second pass over the assembled pair. Read from the installed
  /// `FlagEmbedding`'s own `compute_score_single_gpu` (`.superpowers/sdd/phase-5-facts.md` §2.3):
  /// `query_max_length = max_length * 3 // 4`, then the final assembly truncates `only_second`. The opposite
  /// policy from `LongestFirst`, not a variant of it: a query already at its own three-quarter cap is never
  /// shortened further no matter how long the document is, where `LongestFirst` would keep trimming whichever
  /// side is still longer.
  ///
  /// When the query's share and the pair's special tokens fill the budget, the document is cut to zero tokens,
  /// as `scripts/gen_reference.py`'s `encode_pair_preserve_query` cuts it. The share and the special tokens can
  /// exceed `max_length` only at a `max_length` of at most four times one less than the special tokens: 8 or less
  /// for BERT's three-token template, 12 or less for the four-token templates. There a query longer than
  /// `max_length` minus the special tokens makes the pair longer than `max_length` rather than being cut
  /// shorter, again as that encoder builds it; at any larger `max_length` no pair is longer than it.
  PreserveQueryToThreeQuarters,
}

impl TextTokenizer {
  /// Refuses a `max_length` that leaves a (query, document) pair no room for one real token beside the special
  /// tokens the post-processor adds to every pair: three for BERT's template, four for the RoBERTa and XLM-RoBERTa
  /// ones, where `from_file` counts only the two a single text gets.
  pub fn require_pair_room(&self) -> Result<()> {
    let added = added_tokens(&self.inner, true);
    if self.max_length <= added {
      return Err(too_small(self.max_length, added, true));
    }
    Ok(())
  }

  /// Encodes a batch of (query, document) pairs into one padded batch — the pair-input counterpart of `encode`,
  /// and the entry point `.superpowers/sdd/phase-5-facts.md`'s own intro names as missing: the tokenizer that
  /// only ever builds a single sequence. `policy` decides how a pair over `max_length` is cut down to fit; it is
  /// a parameter here, read fresh on every call, rather than a second field on `TextTokenizer` alongside
  /// `padding`, because a single tokenizer instance already serves every checkpoint's own `default_max_length`
  /// through the one `max_length` it was built with — the truncation *policy* is the one axis this crate carries
  /// as per-call, per-entry data instead (`registry::rerank::RerankEntry::input`), the same discipline
  /// `multi_vector::late_interaction_score_for` already applies to `ScoreReduction`/`MaskedRowFill` rather than
  /// fixing either one at construction time.
  pub fn encode_pairs(
    &self,
    pairs: &[(&str, &str)],
    policy: PairTruncationPolicy,
    device: &Device,
  ) -> Result<EncodedBatch> {
    self.require_pair_room()?;
    let mut encodings = pairs
      .iter()
      .map(|&(query, document)| encode_pair(&self.inner, self.max_length, query, document, policy))
      .collect::<Result<Vec<_>>>()?;
    pad_encodings(&mut encodings, &self.padding).map_err(tokenizer_error)?;
    encodings_to_batch(&encodings, device)
  }

  /// Token counts per (query, document) pair after `policy` cuts it, special tokens included: `encode_pairs`'s
  /// own `EncodedBatch::lengths` for the same pairs, from the same `encode_pair` call and the same real-token
  /// count, since padding only appends masked positions. Nothing is padded or stacked here, because a caller's
  /// whole candidate list reaches this at once, the reason `count` does not pad either.
  pub fn count_pairs(
    &self,
    pairs: &[(&str, &str)],
    policy: PairTruncationPolicy,
  ) -> Result<Vec<usize>> {
    self.require_pair_room()?;
    pairs
      .iter()
      .map(|&(query, document)| {
        encode_pair(&self.inner, self.max_length, query, document, policy)
          .map(|encoding| real_tokens(encoding.get_attention_mask()))
      })
      .collect()
  }
}

/// Encodes one (query, document) pair per `policy` — the free function `TextTokenizer::encode_pairs` maps its
/// own batch over, kept a plain function of `tokenizer`/`max_length` rather than a second `impl TextTokenizer`
/// block so `PairTruncationPolicy`'s own definition and the code that reads it stay in the same file, the same
/// locality `multi_vector::MaskedRowFill`/`ScoreReduction` already have beside `late_interaction_score`.
pub(super) fn encode_pair(
  tokenizer: &Tokenizer,
  max_length: usize,
  query: &str,
  document: &str,
  policy: PairTruncationPolicy,
) -> Result<Encoding> {
  match policy {
    PairTruncationPolicy::LongestFirst => tokenizer
      .encode((query, document), true)
      .map_err(tokenizer_error),
    PairTruncationPolicy::PreserveQueryToThreeQuarters => {
      encode_pair_preserving_query(tokenizer, max_length, query, document)
    }
  }
}

/// `FlagEmbedding`'s own three-stage algorithm (`.superpowers/sdd/phase-5-facts.md` §2.3), reproduced stage by
/// stage: (1) the query alone, truncated to three quarters of `max_length`; (2) the document alone; (3) the
/// document cut to whatever the query leaves of the budget once the pair's special tokens are reserved, zero
/// tokens when the query leaves nothing, then the special tokens added around both. The cut is computed here
/// rather than through `tokenizers::truncate_encodings` with `OnlySecond`, which refuses to cut a document all the
/// way to zero (`SequenceTooShort`) where the reference's encoder cuts it.
fn encode_pair_preserving_query(
  tokenizer: &Tokenizer,
  max_length: usize,
  query: &str,
  document: &str,
) -> Result<Encoding> {
  let mut query_encoding = tokenizer.encode(query, false).map_err(tokenizer_error)?;
  query_encoding.truncate((max_length * 3) / 4, 0, TruncationDirection::Right);
  let mut document_encoding = tokenizer.encode(document, false).map_err(tokenizer_error)?;
  let budget = max_length.saturating_sub(added_tokens(tokenizer, true));
  document_encoding.truncate(
    budget.saturating_sub(query_encoding.len()),
    0,
    TruncationDirection::Right,
  );
  with_special_tokens(tokenizer, query_encoding, document_encoding)
}

/// The published post-processor's special tokens around an already cut pair, through the same `process` call
/// `Tokenizer::post_process` makes, without the truncation `TextTokenizer` installs on the tokenizer: at a
/// `max_length` of at most four times one less than the special tokens, that truncation would cut a query longer
/// than `max_length` minus the special tokens down to that length, under its three-quarter share, which the
/// reference's encoder, calling `post_process` with truncation off, never does.
pub(super) fn with_special_tokens(
  tokenizer: &Tokenizer,
  query: Encoding,
  document: Encoding,
) -> Result<Encoding> {
  match tokenizer.get_post_processor() {
    Some(processor) => processor
      .process(query, Some(document), true)
      .map_err(tokenizer_error),
    None => <dyn PostProcessor>::default_process(vec![query, document], true)
      .map_err(tokenizer_error)?
      .pop()
      .ok_or_else(|| {
        CanddingError::Tokenizer("the default post-processor merged no encoding".to_string())
      }),
  }
}
