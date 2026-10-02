use candle_core::DType;

use crate::models::RerankHead;
use crate::registry::DtypeSupport;
use crate::registry::Family;
use crate::registry::Support;
use crate::registry::WeightsFormat;
use crate::registry::rerank::RerankInput;
use crate::registry::rerank::entry::RerankEntry;
use crate::rerank::ScoreActivation;
use crate::tokenizer::PairTruncationPolicy;

/// `BAAI/bge-reranker-base`: a stock `XLMRobertaForSequenceClassification` at `xlm-roberta-base` scale. Activation,
/// truncation and length are the defaults of FlagEmbedding's `FlagReranker`, its reference: the raw logit, and the
/// query cut to three quarters of 512 tokens first. F16 misses its ceiling on the CPU, so it is accelerator-only.
pub(super) const BGE_RERANKER_BASE: RerankEntry = RerankEntry {
  id: "BAAI/bge-reranker-base",
  family: Family::XlmRoberta,
  head: RerankHead::RobertaClassificationHead,
  default_max_length: 512,
  score_activation: ScoreActivation::Identity,
  input: RerankInput::Pair {
    truncation: PairTruncationPolicy::PreserveQueryToThreeQuarters,
  },
  alibi_variant: None,
  position_scheme: None,
  default_dtype: DType::F32,
  cpu: Support::Verified,
  metal: Support::Verified,
  cuda: Support::Untested,
  dtypes: DtypeSupport::verified(),
  license: "MIT",
  size_gb: 1.11,
  phase: 5,
  weights: WeightsFormat::Safetensors,
  gated: false,
  accel_only_dtypes: &[DType::F16],
  cell_exceptions: &[],
};
