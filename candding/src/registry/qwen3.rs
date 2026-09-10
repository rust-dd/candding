use candle_core::DType;

use super::DtypeSupport;
use super::Family;
use super::Support;
use super::entry::Entry;
use crate::pooling::Pooling;

/// The official prompt: `Query:` is followed by the text with no space, as in the model card and `config_sentence_transformers.json`.
const QUERY: &str = "Instruct: {instruction}\nQuery:{text}";
const INSTRUCTION: &str =
  "Given a web search query, retrieve relevant passages that answer the query";

/// Statuses start `Pending` and flip to `Verified` in the commit that lands each model's golden run.
const PENDING: DtypeSupport = DtypeSupport {
  f32: Support::Pending,
  f16: Support::Pending,
  bf16: Support::Pending,
};

/// The 8B checkpoint is 32 GB in F32, which no machine in this project can load; F32 stays untested.
const PENDING_HALF: DtypeSupport = DtypeSupport {
  f32: Support::Untested,
  f16: Support::Pending,
  bf16: Support::Pending,
};

/// All three dtypes proven by a completed golden run.
const VERIFIED: DtypeSupport = DtypeSupport {
  f32: Support::Verified,
  f16: Support::Verified,
  bf16: Support::Verified,
};

const fn qwen3(
  id: &'static str,
  dim: usize,
  size_gb: f32,
  default_dtype: DType,
  dtypes: DtypeSupport,
  cpu: Support,
  metal: Support,
) -> Entry {
  Entry {
    id,
    family: Family::Qwen3,
    dim,
    default_max_length: 8192,
    pooling: Pooling::LastToken,
    cpu,
    metal,
    cuda: Support::Untested,
    query_template: Some(QUERY),
    passage_template: None,
    default_instruction: Some(INSTRUCTION),
    dense_dirs: &[],
    mrl: true,
    gated: false,
    default_dtype,
    dtypes,
    license: "Apache-2.0",
    size_gb,
    phase: 1,
  }
}

/// Half dtypes are verified on Metal. F16 on CPU is not part of the suite: candle's CPU f16 matmul accumulates in f16 and reaches only cosine 0.9971 against the fp32 reference on the one-token empty-string fixture, where the same run on Metal passes.
const QWEN3_0_6B: Entry = qwen3(
  "Qwen/Qwen3-Embedding-0.6B",
  1024,
  1.19,
  DType::F32,
  VERIFIED,
  Support::Verified,
  Support::Verified,
);

pub(super) const ENTRIES: &[Entry] = &[
  QWEN3_0_6B,
  qwen3(
    "Qwen/Qwen3-Embedding-4B",
    2560,
    8.0,
    DType::BF16,
    PENDING,
    Support::Pending,
    Support::Pending,
  ),
  qwen3(
    "Qwen/Qwen3-Embedding-8B",
    4096,
    15.1,
    DType::BF16,
    PENDING_HALF,
    Support::Pending,
    Support::Pending,
  ),
];
