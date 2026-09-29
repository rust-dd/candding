use candle_core::DType;

use super::*;
use crate::models::RerankHead;
use crate::registry::BackendSupport;
use crate::registry::Family;
use crate::registry::Support;
use crate::rerank::ScoreActivation;
use crate::tokenizer::PairTruncationPolicy;

mod cells;
mod jina_v2;
mod qwen3;

/// `cross-encoder/ms-marco-MiniLM-L6-v2` is the first entry this registry carries (Phase 5a Part 2). Phase 5a
/// Part 1's `the_entry_array_is_still_empty` predicted this exact test would replace it once a real entry landed, the same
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
    descriptor.input,
    RerankInput::Pair {
      truncation: PairTruncationPolicy::LongestFirst
    },
    "measured live: an artificially long pair truncated to a near-even split"
  );
  assert_eq!(descriptor.default_max_length, 512);
  assert_eq!(descriptor.phase, 5);
  assert!(!descriptor.gated);
  assert_eq!(descriptor.license, "Apache-2.0");
}

/// `jinaai/jina-reranker-v1-tiny-en` shares `RerankHead::BertPooler` with `ms-marco` but runs a different
/// encoder family, and its own truncation policy was measured directly in Phase 5a Part 2 rather than assumed by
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
    descriptor.input,
    RerankInput::Pair {
      truncation: PairTruncationPolicy::LongestFirst
    },
    "measured live in Phase 5a Part 2, not assumed by similarity to ms-marco"
  );
  assert_eq!(descriptor.default_max_length, 512);
  assert_eq!(descriptor.phase, 5);
  assert!(!descriptor.gated);
  assert_eq!(descriptor.license, "Apache-2.0");
}

/// `BAAI/bge-reranker-base` is Phase 5a Part 3's first entry, the first on `RerankHead::RobertaClassificationHead`;
/// `BAAI/bge-reranker-v2-m3`, the next test's, is the "prove one shape, then the sibling is nearly free" second
/// half of that part's ordering.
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
    descriptor.input,
    RerankInput::Pair {
      truncation: PairTruncationPolicy::PreserveQueryToThreeQuarters
    },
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
    descriptor.input,
    RerankInput::Pair {
      truncation: PairTruncationPolicy::PreserveQueryToThreeQuarters
    },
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

/// A position scheme is the flash family's convention alone: an entry names one exactly when its family is
/// `Family::XlmRobertaFlash`, as only a `Family::JinaBert` entry can name an ALiBi slope variant, and the descriptor
/// serializes it by its `config.json` spelling, `null` otherwise.
#[test]
fn every_entry_names_a_position_scheme_exactly_when_its_family_is_the_flash_one() {
  for descriptor in all() {
    let flash = descriptor.family == Family::XlmRobertaFlash;
    assert_eq!(
      descriptor.position_scheme.is_some(),
      flash,
      "{}",
      descriptor.id
    );
    let json = serde_json::to_value(&descriptor).unwrap();
    assert_eq!(
      json["position_scheme"].is_null(),
      !flash,
      "{}",
      descriptor.id
    );
  }
}

/// The entries whose default dtype is BF16, as their embedding siblings' is: `Qwen/Qwen3-Reranker-4B`'s verified
/// configuration is BF16 on Metal, and `Qwen/Qwen3-Reranker-8B`'s F32 weights are 32.75 GB.
const DEFAULT_BF16: &[&str] = &["Qwen/Qwen3-Reranker-4B", "Qwen/Qwen3-Reranker-8B"];

/// Every other entry loads F32 when the caller names no dtype, and the descriptor serializes the dtype by name.
#[test]
fn every_entry_defaults_to_f32_but_the_bf16_ones() {
  for descriptor in all() {
    let (dtype, name) = if DEFAULT_BF16.contains(&descriptor.id.as_str()) {
      (DType::BF16, "bf16")
    } else {
      (DType::F32, "f32")
    };
    assert_eq!(descriptor.default_dtype, dtype, "{}", descriptor.id);
    let json = serde_json::to_value(&descriptor).unwrap();
    assert_eq!(json["default_dtype"], name, "{}", descriptor.id);
  }
}

#[test]
fn all_and_by_phase_carry_exactly_these_eight_entries() {
  let all = all();
  assert_eq!(all.len(), 8, "{all:?}");
  let phase5 = by_phase(5);
  assert_eq!(phase5.len(), 8, "{phase5:?}");
  assert!(!dtype_needs_accelerator(
    "cross-encoder/ms-marco-MiniLM-L6-v2",
    DType::F32
  ));
}

/// The entries registered before their processor F32 golden run landed: each has exactly that one cell
/// `Pending`, through a model-wide `cpu: Pending` whose other dtypes the processor refuses. The commit that records
/// the run's result flips the status and removes the id here; an id left here once its cell has flipped fails.
const AWAITING_CPU_F32: &[&str] = &["Qwen/Qwen3-Reranker-4B"];

/// No other catalog cell may be left `Pending`: this milestone's own commit is the one whose golden runs prove the
/// flip, the rerank registry's own counterpart of
/// `registry::multi_vector::tests::status::every_registered_multi_vector_entry_has_already_flipped_past_pending`.
#[test]
fn every_registered_rerank_entry_has_already_flipped_past_pending() {
  for id in AWAITING_CPU_F32 {
    assert!(
      lookup(id).is_some(),
      "{id} awaits a run but is not registered"
    );
  }
  for d in all() {
    let awaiting = AWAITING_CPU_F32.contains(&d.id.as_str());
    assert_eq!(d.backends.cpu == Support::Pending, awaiting, "{} cpu", d.id);
    assert_ne!(d.backends.metal, Support::Pending, "{}", d.id);
    assert_ne!(d.backends.cuda, Support::Pending, "{}", d.id);
    for (dtype, row) in [
      (DType::F32, d.dtype_backends.f32),
      (DType::F16, d.dtype_backends.f16),
      (DType::BF16, d.dtype_backends.bf16),
    ] {
      for (device, status) in [("cpu", row.cpu), ("metal", row.metal), ("cuda", row.cuda)] {
        let pending_here = awaiting && dtype == DType::F32 && device == "cpu";
        assert_eq!(
          status == Support::Pending,
          pending_here,
          "{} {dtype:?} on {device}: {status:?}",
          d.id
        );
      }
    }
  }
}

/// The row every catalog reader sees for F16 and BF16 after the recalibration against PyTorch's own half-precision
/// deviation: both verified on Metal and refused on the processor, where candle's F16 misses the checkpoint's
/// ceiling and candle has no BF16 matmul.
fn assert_accelerator_only_f16_and_bf16(id: &str) {
  let descriptor = lookup(id).expect("registered");
  let accelerator_only = BackendSupport {
    cpu: Support::Unsupported,
    metal: Support::Verified,
    cuda: Support::Untested,
  };
  assert_eq!(descriptor.dtype_backends.f16, accelerator_only, "{id} f16");
  assert_eq!(
    descriptor.dtype_backends.bf16, accelerator_only,
    "{id} bf16"
  );
  assert!(dtype_needs_accelerator(id, DType::F16), "{id}");
}

/// The entry's flat `dtypes` are `Verified` on the accelerator's evidence alone; the row must not extend F16 to the
/// processor, where its worst pair is more than four times the ceiling (`bge_reranker_base.rs`'s figures). BF16
/// passes on Metal, below PyTorch's own BF16 deviation for this checkpoint.
#[test]
fn bge_reranker_base_f16_is_accelerator_only_and_bf16_is_verified_on_metal() {
  assert_accelerator_only_f16_and_bf16("BAAI/bge-reranker-base");
}

/// The other three entries changed status in the same recalibration: F16 turned accelerator-only for each, and
/// BF16 keeps its Metal verification.
#[test]
fn the_other_three_rerank_entries_are_f16_accelerator_only_and_bf16_verified_on_metal() {
  for id in [
    "cross-encoder/ms-marco-MiniLM-L6-v2",
    "jinaai/jina-reranker-v1-tiny-en",
    "BAAI/bge-reranker-v2-m3",
  ] {
    assert_accelerator_only_f16_and_bf16(id);
  }
}

/// The negative control: an accelerator-only F16 narrows only F16. No entry names F32 accelerator-only, so no
/// entry's F32 reads `Unsupported` on the processor, and an entry verified on both devices reads the same F32 status
/// on each. The two that are not are `Qwen/Qwen3-Reranker-4B`, whose processor F32 run is pending and whose Metal
/// F32 did not fit the machine, and `Qwen/Qwen3-Reranker-8B`, whose F32 fits neither device; `tests/qwen3.rs`
/// pins both.
#[test]
fn accelerator_only_f16_leaves_f32_the_same_on_cpu_and_metal() {
  for descriptor in all() {
    let f32 = descriptor.dtype_backends.f32;
    assert!(
      !dtype_needs_accelerator(&descriptor.id, DType::F32),
      "{}",
      descriptor.id
    );
    assert_ne!(f32.cpu, Support::Unsupported, "{}", descriptor.id);
    if descriptor.backends.cpu == Support::Verified
      && descriptor.backends.metal == Support::Verified
    {
      assert_eq!(f32.cpu, f32.metal, "{}", descriptor.id);
      assert_eq!(f32.cpu, Support::Verified, "{}", descriptor.id);
    }
  }
}
