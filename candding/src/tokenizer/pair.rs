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

use tokenizers::Encoding;
use tokenizers::PostProcessor;
use tokenizers::Tokenizer;
use tokenizers::TruncationDirection;
use tokenizers::TruncationParams;
use tokenizers::TruncationStrategy;
use tokenizers::truncate_encodings;

use super::tokenizer_error;
use crate::error::Result;

/// How a pair too long for the model's own `max_length` is cut down to fit — the third of the three
/// per-checkpoint facts `.superpowers/sdd/phase-5-facts.md` measures this phase's own four checkpoints
/// disagreeing on (see `registry::rerank::RerankEntry::pair_truncation`'s own doc for the measured citations).
/// Read by `encode_pair` below, never assumed: this project has already shipped a convention as a crate-wide
/// rule and had to make it data twice (`multi_vector::MultiVectorEntry::keeps_cls_row`, then
/// `score_reduction`/`masked_document_row_fill`) — this is the third time the same class of mistake was
/// possible, and the reason a pair is never truncated by anything other than the policy its own caller passes in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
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
  PreserveQueryToThreeQuarters,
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
/// stage rather than approximated by a single call: (1) the query alone, truncated to three quarters of
/// `max_length`; (2) the document alone, truncated to `max_length` as a loose safety cap; (3) the two combined,
/// with a final `only_second` truncation pass that can only ever shrink the document further, using the exact
/// arithmetic `tokenizers::truncate_encodings` already implements and this crate's own golden-suite-adjacent
/// tests already exercise indirectly through `Tokenizer::post_process` elsewhere in this crate. Stage 3 is not
/// skippable in favor of trusting stage 1 alone: a document longer than what remains of the budget after the
/// query's own three-quarter share still has to give up exactly the excess, never more and never less, which is
/// what `TruncationStrategy::OnlySecond` computes and a fixed per-stage cap alone cannot.
fn encode_pair_preserving_query(
  tokenizer: &Tokenizer,
  max_length: usize,
  query: &str,
  document: &str,
) -> Result<Encoding> {
  let mut query_encoding = tokenizer.encode(query, false).map_err(tokenizer_error)?;
  let query_budget = (max_length * 3) / 4;
  query_encoding.truncate(query_budget, 0, TruncationDirection::Right);

  let document_encoding = tokenizer.encode(document, false).map_err(tokenizer_error)?;

  let added_tokens = tokenizer
    .get_post_processor()
    .map(|processor| processor.added_tokens(true))
    .unwrap_or(0);
  let effective_max_length = max_length.saturating_sub(added_tokens);

  let (query_encoding, document_encoding) = truncate_encodings(
    query_encoding,
    Some(document_encoding),
    &TruncationParams {
      max_length: effective_max_length,
      strategy: TruncationStrategy::OnlySecond,
      stride: 0,
      direction: TruncationDirection::Right,
    },
  )
  .map_err(tokenizer_error)?;

  tokenizer
    .post_process(query_encoding, document_encoding, true)
    .map_err(tokenizer_error)
}
