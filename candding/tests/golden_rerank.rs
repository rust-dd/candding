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
