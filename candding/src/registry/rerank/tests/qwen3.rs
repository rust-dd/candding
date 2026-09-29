//! `Qwen/Qwen3-Reranker-0.6B`, Phase 5b's first entry: a decoder scored by its `LogitScore` head over a rendered
//! prompt, each convention the entry carries pinned against the file it was read from.

use std::borrow::Cow;

use super::*;
use crate::models::Unembedding;
use crate::tokenizer::PromptTemplate;

const ID: &str = "Qwen/Qwen3-Reranker-0.6B";

#[test]
fn qwen3_reranker_0_6b_is_registered_with_its_own_measured_shape() {
  let descriptor = lookup(ID).expect("Qwen/Qwen3-Reranker-0.6B must be registered");
  assert_eq!(descriptor.id, ID);
  assert_eq!(descriptor.family, Family::Qwen3);
  assert_eq!(
    descriptor.head,
    RerankHead::LogitScore {
      true_token_id: 9693,
      false_token_id: 2152,
      unembedding: Unembedding::Tied,
    },
    "1_LogitScore/config.json, and config.json's tie_word_embeddings: true"
  );
  let json = serde_json::to_value(&descriptor).unwrap();
  assert_eq!(json["head"]["unembedding"], "tied");
  assert_eq!(
    descriptor.score_activation,
    ScoreActivation::Identity,
    "config_sentence_transformers.json's activation_fn"
  );
  assert_eq!(
    descriptor.input,
    RerankInput::Prompt {
      template: PromptTemplate::Qwen3Reranker,
      default_instruction: Cow::Borrowed(
        "Given a web search query, retrieve relevant passages that answer the query"
      ),
    },
    "config_sentence_transformers.json's prompts.query"
  );
  assert_eq!(
    descriptor.default_max_length, 8192,
    "the model card's max_length"
  );
  assert_eq!(descriptor.default_dtype, DType::F32);
  assert_eq!(descriptor.phase, 5);
  assert!(!descriptor.gated);
  assert_eq!(descriptor.license, "Apache-2.0");
}

/// Every cell follows from this part's golden runs of the three modules on both devices: F32 verified on both, F16
/// verified on Metal and refused on the processor, where candle's worst pair misses the checkpoint's ceiling, and
/// BF16 verified on Metal and refused on the processor, which has no BF16 matmul.
#[test]
fn qwen3_reranker_0_6b_is_f32_verified_on_both_devices_and_f16_accelerator_only() {
  assert_accelerator_only_f16_and_bf16(ID);
  let descriptor = lookup(ID).expect("registered");
  let both = BackendSupport {
    cpu: Support::Verified,
    metal: Support::Verified,
    cuda: Support::Untested,
  };
  assert_eq!(descriptor.backends, both);
  assert_eq!(descriptor.dtype_backends.f32, both);
}

/// The facts every Qwen3 reranker entry shares, each read from a file the three sizes publish byte-identical
/// (`.superpowers/sdd/phase-5b-facts.md` §11): the head's ids, the activation, the prompt input and its default
/// instruction, the maximum and the licence; and the size's own unembedding, its `config.json`'s
/// `tie_word_embeddings` (facts §7), which the descriptor serializes on the head.
fn assert_qwen3_reranker_shape(id: &str, unembedding: Unembedding) -> RerankDescriptor {
  let descriptor = lookup(id).unwrap_or_else(|| panic!("{id} must be registered"));
  assert_eq!(descriptor.id, id);
  assert_eq!(descriptor.family, Family::Qwen3, "{id}");
  assert_eq!(
    descriptor.head,
    RerankHead::LogitScore {
      true_token_id: 9693,
      false_token_id: 2152,
      unembedding,
    },
    "{id}: 1_LogitScore/config.json and config.json's tie_word_embeddings"
  );
  let json = serde_json::to_value(&descriptor).unwrap();
  assert_eq!(json["head"]["unembedding"], unembedding.name(), "{id}");
  assert_eq!(
    descriptor.score_activation,
    ScoreActivation::Identity,
    "{id}"
  );
  assert_eq!(
    descriptor.input,
    RerankInput::Prompt {
      template: PromptTemplate::Qwen3Reranker,
      default_instruction: Cow::Borrowed(
        "Given a web search query, retrieve relevant passages that answer the query"
      ),
    },
    "{id}: config_sentence_transformers.json's prompts.query"
  );
  assert_eq!(
    descriptor.default_max_length, 8192,
    "{id}: the model card's max_length"
  );
  assert_eq!(descriptor.phase, 5, "{id}");
  assert!(!descriptor.gated, "{id}");
  assert_eq!(descriptor.license, "Apache-2.0", "{id}");
  descriptor
}

/// The 4B defaults to BF16, as its embedding sibling does: its verified configuration, BF16 on Metal.
#[test]
fn qwen3_reranker_4b_is_registered_with_its_own_measured_shape() {
  let descriptor = assert_qwen3_reranker_shape("Qwen/Qwen3-Reranker-4B", Unembedding::Tied);
  assert_eq!(descriptor.default_dtype, DType::BF16);
  let json = serde_json::to_value(&descriptor).unwrap();
  assert_eq!(json["default_dtype"], "bf16");
  assert_eq!(descriptor.size_gb, 8.04, "two shards, 8 043 614 960 bytes");
}

/// The 8B defaults to BF16, as its embedding sibling does: its F32 weights are 32.75 GB. Its `config.json` says
/// `tie_word_embeddings: false`, so its head reads the rows of its own `lm_head.weight`.
#[test]
fn qwen3_reranker_8b_is_registered_with_its_own_measured_shape() {
  let descriptor = assert_qwen3_reranker_shape("Qwen/Qwen3-Reranker-8B", Unembedding::Untied);
  assert_eq!(descriptor.default_dtype, DType::BF16);
  let json = serde_json::to_value(&descriptor).unwrap();
  assert_eq!(json["default_dtype"], "bf16");
  assert_eq!(
    descriptor.size_gb, 16.38,
    "five shards, 16 377 142 272 bytes"
  );
}

/// Every cell follows from this part's runs: the processor's F32 run had not run when the entry was registered,
/// Metal F32 did not fit the machine, F16 missed its ceiling on both devices, and BF16 passed on Metal and is refused
/// on the processor.
#[test]
fn qwen3_reranker_4b_is_bf16_verified_on_metal_with_f16_unsupported_and_cpu_f32_pending() {
  let id = "Qwen/Qwen3-Reranker-4B";
  let descriptor = lookup(id).expect("registered");
  let row = |cpu, metal, cuda| BackendSupport { cpu, metal, cuda };
  let (pending, verified, untested, unsupported) = (
    Support::Pending,
    Support::Verified,
    Support::Untested,
    Support::Unsupported,
  );
  assert_eq!(descriptor.backends, row(pending, verified, untested));
  assert_eq!(
    descriptor.dtype_backends.f32,
    row(pending, untested, untested)
  );
  assert_eq!(
    descriptor.dtype_backends.f16,
    row(unsupported, unsupported, unsupported)
  );
  assert_eq!(
    descriptor.dtype_backends.bf16,
    row(unsupported, verified, untested)
  );
  assert!(!dtype_needs_accelerator(id, DType::F16));
}

/// Every cell follows from the 8B's Metal runs: BF16 passed there, the F16 module was stopped during the load, so
/// Metal F16 stays untested, F32 fits neither device, and the processor refuses F16 conservatively and BF16 as for
/// every entry.
#[test]
fn qwen3_reranker_8b_is_bf16_verified_on_metal_with_metal_f16_and_f32_untested() {
  let id = "Qwen/Qwen3-Reranker-8B";
  let descriptor = lookup(id).expect("registered");
  let row = |cpu, metal, cuda| BackendSupport { cpu, metal, cuda };
  let (verified, untested, unsupported) =
    (Support::Verified, Support::Untested, Support::Unsupported);
  assert_eq!(descriptor.backends, row(untested, verified, untested));
  assert_eq!(
    descriptor.dtype_backends.f32,
    row(untested, untested, untested)
  );
  assert_eq!(
    descriptor.dtype_backends.f16,
    row(unsupported, untested, untested)
  );
  assert_eq!(
    descriptor.dtype_backends.bf16,
    row(unsupported, verified, untested)
  );
  assert!(dtype_needs_accelerator(id, DType::F16));
}
