//! What a rerank entry feeds its model, as one field. Phase 5a's four checkpoints all read a (query, document)
//! segment pair and differ only in how an over-long pair is cut, so their entries carried a bare
//! `PairTruncationPolicy`; this type names the input kind itself, so an entry whose input is not a pair states
//! that instead of carrying a policy it never reads.

use serde::Deserialize;
use serde::Serialize;

use crate::tokenizer::PairTruncationPolicy;

/// How a reranker's query and document become the token ids its model reads.
///
/// It serializes with a `kind` tag, `{"kind": "pair", "truncation": "longest_first"}`: the one shape
/// `candding describe --json`, `list-models --json`, `models.json`, every `rerank_meta.json` and every
/// `scripts/rerank/*.json` carry, so a value copied from one surface compares equal on any other.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RerankInput {
  /// The query and the document as the two segments of one pair, laid out by the published tokenizer's own
  /// pair post-processor, and cut by `truncation` when the pair is longer than the maximum length.
  Pair { truncation: PairTruncationPolicy },
}

impl RerankInput {
  /// The truncation policy of a pair input.
  pub fn pair_truncation(&self) -> Option<PairTruncationPolicy> {
    match self {
      RerankInput::Pair { truncation } => Some(*truncation),
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  /// The tag and the field names are the serialized contract every surface shares.
  #[test]
  fn a_pair_input_serializes_with_its_kind_and_truncation() {
    let input = RerankInput::Pair {
      truncation: PairTruncationPolicy::PreserveQueryToThreeQuarters,
    };
    let json = serde_json::to_value(&input).unwrap();
    assert_eq!(
      json,
      serde_json::json!({"kind": "pair", "truncation": "preserve_query_to_three_quarters"})
    );
    assert_eq!(serde_json::from_value::<RerankInput>(json).unwrap(), input);
    assert_eq!(
      input.pair_truncation(),
      Some(PairTruncationPolicy::PreserveQueryToThreeQuarters)
    );
  }
}
