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

/// The 0.6B checkpoint passed the CPU and Metal golden runs in f32 on 2026-09-10. Both half dtypes miss
/// `Tolerance::HALF` on the same input (index 3): f16 on CPU cosine 0.997143 / max_abs 2.55e-2, bf16 on
/// Metal (its only backend, since candle has no CPU bf16 matmul) cosine 0.999264 / max_abs 3.01e-2,
/// against the 0.998 / 2e-2 floor. f16 itself passes on Metal, but `DtypeSupport` has no per-backend
/// column, so the stricter, CPU-observed result stands.
const DTYPES_0_6B: DtypeSupport = DtypeSupport {
  f32: Support::Verified,
  f16: Support::Unsupported,
  bf16: Support::Unsupported,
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

pub(super) const ENTRIES: &[Entry] = &[
  qwen3(
    "Qwen/Qwen3-Embedding-0.6B",
    1024,
    1.19,
    DType::F32,
    DTYPES_0_6B,
    Support::Verified,
    Support::Verified,
  ),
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
