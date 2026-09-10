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

const fn qwen3(
  id: &'static str,
  dim: usize,
  size_gb: f32,
  default_dtype: DType,
  dtypes: DtypeSupport,
) -> Entry {
  Entry {
    id,
    family: Family::Qwen3,
    dim,
    default_max_length: 8192,
    pooling: Pooling::LastToken,
    cpu: Support::Pending,
    metal: Support::Pending,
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

pub(super) const ENTRIES: &[Entry] = &[
  qwen3("Qwen/Qwen3-Embedding-0.6B", 1024, 1.19, DType::F32, PENDING),
  qwen3("Qwen/Qwen3-Embedding-4B", 2560, 8.0, DType::BF16, PENDING),
  qwen3(
    "Qwen/Qwen3-Embedding-8B",
    4096,
    15.1,
    DType::BF16,
    PENDING_HALF,
  ),
];
