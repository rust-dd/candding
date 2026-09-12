#[macro_use]
mod support;

use candding::CanddingError;
use candding::DType;
use candding::TextEmbedding;
use support::Tolerance;

// Eight heads, which take ALiBi's power-of-two slope branch, and the only one of the six with a 512-wide vector.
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

// Twelve heads, which take ALiBi's interpolated slope branch: the eight powers of two followed by
// 2^-0.5 … 2^-3.5, so the slopes are not monotonic in head order.
golden_dense!(jina_embeddings_v2_base_en, "jinaai/jina-embeddings-v2-base-en");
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
