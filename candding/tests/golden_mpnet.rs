#[macro_use]
mod support;

use candding::CanddingError;
use candding::DType;
use candding::TextEmbedding;
use support::Tolerance;

golden_dense!(all_mpnet_base_v2, "sentence-transformers/all-mpnet-base-v2");
golden_dense_dtype!(
  all_mpnet_base_v2_f16,
  "sentence-transformers/all-mpnet-base-v2",
  DType::F16
);
golden_dense_dtype!(
  all_mpnet_base_v2_bf16,
  "sentence-transformers/all-mpnet-base-v2",
  DType::BF16
);
