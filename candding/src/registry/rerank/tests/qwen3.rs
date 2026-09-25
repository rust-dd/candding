//! `Qwen/Qwen3-Reranker-0.6B`, Phase 5b's first entry: a decoder scored by its `LogitScore` head over a rendered
//! prompt, each convention the entry carries pinned against the file it was read from.

use std::borrow::Cow;

use super::*;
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
      false_token_id: 2152
    },
    "1_LogitScore/config.json"
  );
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
