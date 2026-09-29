#[macro_use]
mod support;

use candding::CanddingError;
use candding::DType;
use candding::RerankScore;
use candding::TextCrossEncoder;

golden_rerank!(ms_marco, "cross-encoder/ms-marco-MiniLM-L6-v2");
golden_rerank_dtype!(
  ms_marco_f16,
  "cross-encoder/ms-marco-MiniLM-L6-v2",
  DType::F16
);
golden_rerank_dtype!(
  ms_marco_bf16,
  "cross-encoder/ms-marco-MiniLM-L6-v2",
  DType::BF16
);

golden_rerank!(jina_reranker_v1_tiny, "jinaai/jina-reranker-v1-tiny-en");
golden_rerank_dtype!(
  jina_reranker_v1_tiny_f16,
  "jinaai/jina-reranker-v1-tiny-en",
  DType::F16
);
golden_rerank_dtype!(
  jina_reranker_v1_tiny_bf16,
  "jinaai/jina-reranker-v1-tiny-en",
  DType::BF16
);

golden_rerank!(bge_reranker_base, "BAAI/bge-reranker-base");
golden_rerank_dtype!(bge_reranker_base_f16, "BAAI/bge-reranker-base", DType::F16);
golden_rerank_dtype!(
  bge_reranker_base_bf16,
  "BAAI/bge-reranker-base",
  DType::BF16
);

golden_rerank!(bge_reranker_v2_m3, "BAAI/bge-reranker-v2-m3");
golden_rerank_dtype!(
  bge_reranker_v2_m3_f16,
  "BAAI/bge-reranker-v2-m3",
  DType::F16
);
golden_rerank_dtype!(
  bge_reranker_v2_m3_bf16,
  "BAAI/bge-reranker-v2-m3",
  DType::BF16
);

golden_rerank!(
  jina_reranker_v2,
  "jinaai/jina-reranker-v2-base-multilingual"
);
golden_rerank_dtype!(
  jina_reranker_v2_f16,
  "jinaai/jina-reranker-v2-base-multilingual",
  DType::F16
);
golden_rerank_dtype!(
  jina_reranker_v2_bf16,
  "jinaai/jina-reranker-v2-base-multilingual",
  DType::BF16
);

golden_rerank!(qwen3_reranker_0_6b, "Qwen/Qwen3-Reranker-0.6B");
golden_rerank_dtype!(
  qwen3_reranker_0_6b_f16,
  "Qwen/Qwen3-Reranker-0.6B",
  DType::F16
);
golden_rerank_dtype!(
  qwen3_reranker_0_6b_bf16,
  "Qwen/Qwen3-Reranker-0.6B",
  DType::BF16
);

// The 4B's BF16 default turns into F32 on the processor, so `qwen3_reranker_4b` is its F32 module there and
// `qwen3_reranker_4b_f32` runs F32 on the accelerator alone, as `golden_qwen3_4b.rs` does for its embedding sibling.
golden_rerank!(qwen3_reranker_4b, "Qwen/Qwen3-Reranker-4B");
golden_rerank_dtype_accel!(qwen3_reranker_4b_f32, "Qwen/Qwen3-Reranker-4B", DType::F32);
golden_rerank_dtype!(qwen3_reranker_4b_f16, "Qwen/Qwen3-Reranker-4B", DType::F16);
golden_rerank_dtype!(
  qwen3_reranker_4b_bf16,
  "Qwen/Qwen3-Reranker-4B",
  DType::BF16
);

// The 8B's BF16 default turns into F32 on the processor, 32.75 GB its entry leaves untested, so its default-dtype
// module runs on an accelerator only; the two dtype modules are refusal checks on the processor. All three load its
// 16.4 GB of half-precision weights on the accelerator, and `just test-rerank-large` runs them.
golden_rerank_accel!(qwen3_reranker_8b, "Qwen/Qwen3-Reranker-8B");
golden_rerank_dtype!(qwen3_reranker_8b_f16, "Qwen/Qwen3-Reranker-8B", DType::F16);
golden_rerank_dtype!(
  qwen3_reranker_8b_bf16,
  "Qwen/Qwen3-Reranker-8B",
  DType::BF16
);
