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

/// The CPU run of the 4B (F32, 16 GB) takes hours in this suite and is not part of the verification; the F32 path is the one the 0.6B run verified on CPU. On Metal, F32 returns near-zero, uncorrelated output for this model (raw[0] cosine 0.000, max-abs 8.69e-2 against the 1e-2 ceiling; sts spearman NaN) and is Unsupported; F16 and BF16 on Metal match the reference.
const QWEN3_4B: Entry = qwen3(
  "Qwen/Qwen3-Embedding-4B",
  2560,
  8.0,
  DType::BF16,
  DtypeSupport {
    f32: Support::Unsupported,
    f16: Support::Verified,
    bf16: Support::Verified,
  },
  Support::Untested,
  Support::Verified,
);

/// F32 weights are 32 GB and stay untested. F16 on Metal returns near-zero, uncorrelated output for this model (raw[0] cosine 0.000, max-abs 1.42e-1 against the 5e-2 ceiling; sts spearman NaN) and is Unsupported; BF16 on Metal matches the bfloat16 reference (see the fixture's meta.json).
const QWEN3_8B: Entry = qwen3(
  "Qwen/Qwen3-Embedding-8B",
  4096,
  15.1,
  DType::BF16,
  DtypeSupport {
    f32: Support::Untested,
    f16: Support::Unsupported,
    bf16: Support::Verified,
  },
  Support::Untested,
  Support::Verified,
);

pub(super) const ENTRIES: &[Entry] = &[QWEN3_0_6B, QWEN3_4B, QWEN3_8B];
