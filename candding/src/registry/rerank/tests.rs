use candle_core::DType;

use super::*;
use crate::models::RerankHead;
use crate::registry::Family;
use crate::rerank::ScoreActivation;
use crate::tokenizer::PairTruncationPolicy;

/// `cross-encoder/ms-marco-MiniLM-L6-v2` is the first entry this registry carries (Phase 5a Part 2). Part 1's own
/// `the_entry_array_is_still_empty` predicted this exact test would replace it once a real entry landed, the same
/// transition `registry::multi_vector::tests::bge_m3_is_registered_with_its_own_measured_shape`'s own doc names
/// for that catalog's first entry.
#[test]
fn ms_marco_is_registered_with_its_own_measured_shape() {
  let descriptor = lookup("cross-encoder/ms-marco-MiniLM-L6-v2")
    .expect("cross-encoder/ms-marco-MiniLM-L6-v2 must be registered");
  assert_eq!(descriptor.id, "cross-encoder/ms-marco-MiniLM-L6-v2");
  assert_eq!(descriptor.family, Family::Bert);
  assert_eq!(descriptor.head, RerankHead::BertPooler);
  assert_eq!(
    descriptor.score_activation,
    ScoreActivation::Identity,
    "sbert_ce_default_activation_function: Identity, confirmed by a live forward pass"
  );
  assert_eq!(
    descriptor.pair_truncation,
    PairTruncationPolicy::LongestFirst,
    "measured live: an artificially long pair truncated to a near-even split"
  );
  assert_eq!(descriptor.default_max_length, 512);
  assert_eq!(descriptor.phase, 5);
  assert!(!descriptor.gated);
  assert_eq!(descriptor.license, "Apache-2.0");
}

/// `jinaai/jina-reranker-v1-tiny-en` shares `RerankHead::BertPooler` with `ms-marco` but runs a different
/// encoder family, and its own truncation policy was measured directly this part rather than assumed by
/// architectural similarity to its sibling — both facts this test pins so a future edit that quietly reverted
/// either measurement fails here by name.
#[test]
fn jina_reranker_v1_tiny_en_is_registered_with_its_own_measured_shape() {
  let descriptor = lookup("jinaai/jina-reranker-v1-tiny-en")
    .expect("jinaai/jina-reranker-v1-tiny-en must be registered");
  assert_eq!(descriptor.id, "jinaai/jina-reranker-v1-tiny-en");
  assert_eq!(descriptor.family, Family::JinaBert);
  assert_eq!(descriptor.head, RerankHead::BertPooler);
  assert_eq!(
    descriptor.score_activation,
    ScoreActivation::Sigmoid,
    "compute_score (this checkpoint's own blessed scoring method) applies sigmoid unconditionally, \
     even though the bare forward() does not — live-verified, correcting the facts file's own reading"
  );
  assert_eq!(
    descriptor.pair_truncation,
    PairTruncationPolicy::LongestFirst,
    "measured live this part, not assumed by similarity to ms-marco"
  );
  assert_eq!(descriptor.default_max_length, 512);
  assert_eq!(descriptor.phase, 5);
  assert!(!descriptor.gated);
  assert_eq!(descriptor.license, "Apache-2.0");
}

/// `BAAI/bge-reranker-base` is Phase 5a Part 3's own first entry, sharing `RerankHead::
/// RobertaClassificationHead` with no other entry yet — `BAAI/bge-reranker-v2-m3` is still to come, the "prove
/// one shape, then the sibling is nearly free" second half of this part's own ordering.
#[test]
fn bge_reranker_base_is_registered_with_its_own_measured_shape() {
  let descriptor =
    lookup("BAAI/bge-reranker-base").expect("BAAI/bge-reranker-base must be registered");
  assert_eq!(descriptor.id, "BAAI/bge-reranker-base");
  assert_eq!(descriptor.family, Family::XlmRoberta);
  assert_eq!(descriptor.head, RerankHead::RobertaClassificationHead);
  assert_eq!(
    descriptor.score_activation,
    ScoreActivation::Identity,
    "FlagEmbedding's own compute_score defaults normalize=False (raw logit); confirmed against \
     both the installed source and this checkpoint's own model card, whose primary example \
     prints an unbounded, negative raw score"
  );
  assert_eq!(
    descriptor.pair_truncation,
    PairTruncationPolicy::PreserveQueryToThreeQuarters,
    "read from the installed FlagEmbedding's own compute_score_single_gpu: query capped to \
     three quarters of max_length, only the document truncated further"
  );
  assert_eq!(descriptor.default_max_length, 512);
  assert_eq!(descriptor.phase, 5);
  assert!(!descriptor.gated);
  assert_eq!(descriptor.license, "MIT");
}

/// `BAAI/bge-reranker-v2-m3` is Phase 5a Part 3's own second entry — the "nearly free" sibling, same head, same
/// activation, same truncation, over `bge-m3`'s own already-verified encoder scale.
#[test]
fn bge_reranker_v2_m3_is_registered_with_its_own_measured_shape() {
  let descriptor =
    lookup("BAAI/bge-reranker-v2-m3").expect("BAAI/bge-reranker-v2-m3 must be registered");
  assert_eq!(descriptor.id, "BAAI/bge-reranker-v2-m3");
  assert_eq!(descriptor.family, Family::XlmRoberta);
  assert_eq!(descriptor.head, RerankHead::RobertaClassificationHead);
  assert_eq!(
    descriptor.score_activation,
    ScoreActivation::Identity,
    "same FlagReranker class and construction default as bge-reranker-base; confirmed against \
     this checkpoint's own model card, whose primary example also prints an unbounded raw score"
  );
  assert_eq!(
    descriptor.pair_truncation,
    PairTruncationPolicy::PreserveQueryToThreeQuarters,
    "identical mechanism to bge-reranker-base, same installed FlagEmbedding source"
  );
  assert_eq!(
    descriptor.default_max_length, 512,
    "the class-level FlagEmbedding default, not this checkpoint's own wider 8192 tokenizer limit"
  );
  assert_eq!(descriptor.phase, 5);
  assert!(!descriptor.gated);
  assert_eq!(descriptor.license, "Apache-2.0");
}

#[test]
fn all_and_by_phase_carry_exactly_these_four_entries() {
  let all = all();
  assert_eq!(all.len(), 4, "{all:?}");
  let phase5 = by_phase(5);
  assert_eq!(phase5.len(), 4, "{phase5:?}");
  assert!(!dtype_needs_accelerator(
    "cross-encoder/ms-marco-MiniLM-L6-v2",
    DType::F16
  ));
}

/// No catalog entry may be left `Pending`: this milestone's own commit is the one whose golden runs prove the
/// flip, the rerank registry's own counterpart of
/// `registry::multi_vector::tests::status::every_registered_multi_vector_entry_has_already_flipped_past_pending`.
#[test]
fn every_registered_rerank_entry_has_already_flipped_past_pending() {
  for d in all() {
    assert_ne!(
      d.backends.cpu,
      crate::registry::Support::Pending,
      "{}",
      d.id
    );
    assert_ne!(
      d.backends.metal,
      crate::registry::Support::Pending,
      "{}",
      d.id
    );
    assert_ne!(
      d.backends.cuda,
      crate::registry::Support::Pending,
      "{}",
      d.id
    );
    for status in [d.dtypes.f32, d.dtypes.f16, d.dtypes.bf16] {
      assert_ne!(status, crate::registry::Support::Pending, "{}", d.id);
    }
  }
}
