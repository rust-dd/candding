use std::borrow::Cow;

use candle_core::DType;

use crate::models::RerankHead;
use crate::models::Unembedding;
use crate::registry::CellException;
use crate::registry::DtypeSupport;
use crate::registry::Family;
use crate::registry::Support;
use crate::registry::WeightsFormat;
use crate::registry::rerank::RerankInput;
use crate::registry::rerank::entry::RerankEntry;
use crate::rerank::ScoreActivation;
use crate::tokenizer::PromptTemplate;

/// The instruction the Qwen3 rerankers render when a call names none: `config_sentence_transformers.json`'s
/// `prompts.query` under `default_prompt_name: query`, byte-identical across the three sizes, and the fallback the
/// published `chat_template.jinja` itself substitutes for a missing system message.
const DEFAULT_INSTRUCTION: &str =
  "Given a web search query, retrieve relevant passages that answer the query";

/// The Qwen3 rerankers' `LogitScore`, its ids read from `1_LogitScore/config.json`, which the three sizes publish
/// byte-identical: `true_token_id` 9693 ("yes") and `false_token_id` 2152 ("no"). Which matrix the two rows come
/// from differs by size, so each entry states its own `unembedding`.
const fn logit_score(unembedding: Unembedding) -> RerankHead {
  RerankHead::LogitScore {
    true_token_id: 9693,
    false_token_id: 2152,
    unembedding,
  }
}

/// What one size's runs decided: its model-wide statuses `[cpu, metal]` (CUDA untested), its dtype statuses, the
/// dtypes it computes correctly only on an accelerator, and the cells a run decided that the derivation's rules
/// cannot state.
struct Runs {
  devices: [Support; 2],
  dtypes: DtypeSupport,
  accel_only_dtypes: &'static [DType],
  cell_exceptions: &'static [CellException],
}

/// A Qwen3 reranker entry: every size shares the family, the head's token ids, the prompt input, the 8192 default,
/// the activation, the licence and the format, and differs in its id, its size, its unembedding, its default dtype
/// and its runs.
const fn qwen3_reranker(
  id: &'static str,
  size_gb: f32,
  unembedding: Unembedding,
  default_dtype: DType,
  runs: Runs,
) -> RerankEntry {
  let [cpu, metal] = runs.devices;
  RerankEntry {
    id,
    family: Family::Qwen3,
    head: logit_score(unembedding),
    default_max_length: 8192,
    score_activation: ScoreActivation::Identity,
    input: RerankInput::Prompt {
      template: PromptTemplate::Qwen3Reranker,
      default_instruction: Cow::Borrowed(DEFAULT_INSTRUCTION),
    },
    alibi_variant: None,
    position_scheme: None,
    default_dtype,
    cpu,
    metal,
    cuda: Support::Untested,
    dtypes: runs.dtypes,
    license: "Apache-2.0",
    size_gb,
    phase: 5,
    weights: WeightsFormat::Safetensors,
    gated: false,
    accel_only_dtypes: runs.accel_only_dtypes,
    cell_exceptions: runs.cell_exceptions,
  }
}

/// `Qwen/Qwen3-Reranker-0.6B`: the Qwen3 decoder scored by its `LogitScore` module, `yes` minus `no` from the tied
/// embedding table. The score is the raw difference its `CrossEncoder` reports, and the 8192-token default is the model
/// card's, below the 40960 position limit. F16 misses its ceiling on the CPU, so it is accelerator-only.
pub(super) const QWEN3_RERANKER_0_6B: RerankEntry = qwen3_reranker(
  "Qwen/Qwen3-Reranker-0.6B",
  1.19,
  Unembedding::Tied,
  DType::F32,
  Runs {
    devices: [Support::Verified, Support::Verified],
    dtypes: DtypeSupport::verified(),
    accel_only_dtypes: &[DType::F16],
    cell_exceptions: &[],
  },
);

/// `Qwen/Qwen3-Reranker-4B`: the 0.6B's template, ids, instruction and activation over a larger Qwen3 with a tied
/// embedding table. BF16 by default and verified on Metal; F16 misses on both devices, and F32 has run on neither.
pub(super) const QWEN3_RERANKER_4B: RerankEntry = qwen3_reranker(
  "Qwen/Qwen3-Reranker-4B",
  8.04,
  Unembedding::Tied,
  DType::BF16,
  Runs {
    devices: [Support::Pending, Support::Verified],
    dtypes: DtypeSupport {
      f32: Support::Untested,
      f16: Support::Unsupported,
      bf16: Support::Verified,
    },
    accel_only_dtypes: &[],
    cell_exceptions: &[],
  },
);

/// `Qwen/Qwen3-Reranker-8B`: the same prompt and head over the largest Qwen3, its logits from the untied
/// `lm_head.weight`. BF16 by default and verified on Metal; F32 fits neither device, and F16 is refused on the CPU
/// and untested on Metal.
pub(super) const QWEN3_RERANKER_8B: RerankEntry = qwen3_reranker(
  "Qwen/Qwen3-Reranker-8B",
  16.38,
  Unembedding::Untied,
  DType::BF16,
  Runs {
    devices: [Support::Untested, Support::Verified],
    dtypes: DtypeSupport {
      f32: Support::Untested,
      f16: Support::Untested,
      bf16: Support::Verified,
    },
    accel_only_dtypes: &[DType::F16],
    cell_exceptions: &[],
  },
);
