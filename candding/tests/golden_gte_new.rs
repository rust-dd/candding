#[macro_use]
mod support;

use candding::CanddingError;
use candding::DType;
use candding::TextEmbedding;
use support::Tolerance;

golden_dense!(gte_multilingual_base, "Alibaba-NLP/gte-multilingual-base");
golden_dense_dtype!(
  gte_multilingual_base_f16,
  "Alibaba-NLP/gte-multilingual-base",
  DType::F16
);
golden_dense_dtype!(
  gte_multilingual_base_bf16,
  "Alibaba-NLP/gte-multilingual-base",
  DType::BF16
);

golden_dense!(gte_base_en_v1_5, "Alibaba-NLP/gte-base-en-v1.5");
golden_dense_dtype!(
  gte_base_en_v1_5_f16,
  "Alibaba-NLP/gte-base-en-v1.5",
  DType::F16
);
golden_dense_dtype!(
  gte_base_en_v1_5_bf16,
  "Alibaba-NLP/gte-base-en-v1.5",
  DType::BF16
);
