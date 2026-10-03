#[macro_use]
mod support;

use candding::CanddingError;
use candding::DType;
use candding::TextEmbedding;
use support::Tolerance;

golden_dense!(
  jina_embeddings_v2_small_en,
  "jinaai/jina-embeddings-v2-small-en"
);
golden_dense_dtype!(
  jina_embeddings_v2_small_en_f16,
  "jinaai/jina-embeddings-v2-small-en",
  DType::F16
);
golden_dense_dtype!(
  jina_embeddings_v2_small_en_bf16,
  "jinaai/jina-embeddings-v2-small-en",
  DType::BF16
);

golden_dense!(
  jina_embeddings_v2_base_en,
  "jinaai/jina-embeddings-v2-base-en"
);
golden_dense_dtype!(
  jina_embeddings_v2_base_en_f16,
  "jinaai/jina-embeddings-v2-base-en",
  DType::F16
);
golden_dense_dtype!(
  jina_embeddings_v2_base_en_bf16,
  "jinaai/jina-embeddings-v2-base-en",
  DType::BF16
);

golden_dense!(
  jina_embeddings_v2_base_de,
  "jinaai/jina-embeddings-v2-base-de"
);
// CPU F16 returns all-NaN vectors for this checkpoint, so the builder refuses it there.
golden_dense_dtype!(
  jina_embeddings_v2_base_de_f16,
  "jinaai/jina-embeddings-v2-base-de",
  DType::F16
);
golden_dense_dtype!(
  jina_embeddings_v2_base_de_bf16,
  "jinaai/jina-embeddings-v2-base-de",
  DType::BF16
);

golden_dense!(
  jina_embeddings_v2_base_zh,
  "jinaai/jina-embeddings-v2-base-zh"
);
// CPU F16 is refused here too: it returns NaN for some inputs and not others.
golden_dense_dtype!(
  jina_embeddings_v2_base_zh_f16,
  "jinaai/jina-embeddings-v2-base-zh",
  DType::F16
);
golden_dense_dtype!(
  jina_embeddings_v2_base_zh_bf16,
  "jinaai/jina-embeddings-v2-base-zh",
  DType::BF16
);

golden_dense!(
  jina_embeddings_v2_base_es,
  "jinaai/jina-embeddings-v2-base-es"
);
golden_dense_dtype!(
  jina_embeddings_v2_base_es_f16,
  "jinaai/jina-embeddings-v2-base-es",
  DType::F16
);
golden_dense_dtype!(
  jina_embeddings_v2_base_es_bf16,
  "jinaai/jina-embeddings-v2-base-es",
  DType::BF16
);

golden_dense!(
  jina_embeddings_v2_base_code,
  "jinaai/jina-embeddings-v2-base-code"
);
golden_dense_dtype!(
  jina_embeddings_v2_base_code_f16,
  "jinaai/jina-embeddings-v2-base-code",
  DType::F16
);
golden_dense_dtype!(
  jina_embeddings_v2_base_code_bf16,
  "jinaai/jina-embeddings-v2-base-code",
  DType::BF16
);
