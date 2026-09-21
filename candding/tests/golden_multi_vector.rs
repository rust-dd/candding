#[macro_use]
mod support;

use candding::CanddingError;
use candding::DType;
use candding::MultiVectorEmbedding;
use candding::MultiVectorTextEmbedding;

golden_multi_vector!(bge_m3, "BAAI/bge-m3");
golden_multi_vector_dtype!(bge_m3_f16, "BAAI/bge-m3", DType::F16);
golden_multi_vector_dtype!(bge_m3_bf16, "BAAI/bge-m3", DType::BF16);

golden_multi_vector!(colbertv2, "colbert-ir/colbertv2.0");
golden_multi_vector_dtype!(colbertv2_f16, "colbert-ir/colbertv2.0", DType::F16);
golden_multi_vector_dtype!(colbertv2_bf16, "colbert-ir/colbertv2.0", DType::BF16);

golden_multi_vector!(
  answerai_colbert_small,
  "answerdotai/answerai-colbert-small-v1"
);
golden_multi_vector_dtype!(
  answerai_colbert_small_f16,
  "answerdotai/answerai-colbert-small-v1",
  DType::F16
);
golden_multi_vector_dtype!(
  answerai_colbert_small_bf16,
  "answerdotai/answerai-colbert-small-v1",
  DType::BF16
);

golden_multi_vector!(jina_colbert_v2, "jinaai/jina-colbert-v2");
golden_multi_vector_dtype!(jina_colbert_v2_f16, "jinaai/jina-colbert-v2", DType::F16);
golden_multi_vector_dtype!(jina_colbert_v2_bf16, "jinaai/jina-colbert-v2", DType::BF16);
