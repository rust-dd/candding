#[macro_use]
mod support;

use candding::CanddingError;
use candding::DType;
use candding::TextEmbedding;
use support::Tolerance;

golden_dense!(multilingual_e5_base, "intfloat/multilingual-e5-base");
golden_dense!(multilingual_e5_large, "intfloat/multilingual-e5-large");

golden_dense_dtype!(
  multilingual_e5_base_f16,
  "intfloat/multilingual-e5-base",
  DType::F16
);
golden_dense_dtype!(
  multilingual_e5_large_f16,
  "intfloat/multilingual-e5-large",
  DType::F16
);
golden_dense_dtype!(
  multilingual_e5_base_bf16,
  "intfloat/multilingual-e5-base",
  DType::BF16
);
golden_dense_dtype!(
  multilingual_e5_large_bf16,
  "intfloat/multilingual-e5-large",
  DType::BF16
);

golden_dense!(bge_m3, "BAAI/bge-m3");
golden_dense_dtype!(bge_m3_f16, "BAAI/bge-m3", DType::F16);
golden_dense_dtype!(bge_m3_bf16, "BAAI/bge-m3", DType::BF16);

golden_dense!(
  paraphrase_multilingual_mpnet_base_v2,
  "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
);
golden_dense_dtype!(
  paraphrase_multilingual_mpnet_base_v2_f16,
  "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
  DType::F16
);
golden_dense_dtype!(
  paraphrase_multilingual_mpnet_base_v2_bf16,
  "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
  DType::BF16
);
