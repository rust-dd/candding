#[macro_use]
mod support;

use candding::CanddingError;
use candding::DType;
use candding::TextEmbedding;
use support::Tolerance;

// The long fixture (950 tokens) is what exercises the sliding window past 65 keys.
golden_dense!(gte_modernbert_base, "Alibaba-NLP/gte-modernbert-base");
golden_dense_dtype!(
  gte_modernbert_base_f16,
  "Alibaba-NLP/gte-modernbert-base",
  DType::F16
);
golden_dense_dtype!(
  gte_modernbert_base_bf16,
  "Alibaba-NLP/gte-modernbert-base",
  DType::BF16
);
