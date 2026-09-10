#[macro_use]
mod support;

use candding::CanddingError;
use candding::DType;
use candding::TextEmbedding;
use support::Tolerance;

golden_dense!(gemma3_300m, "google/embeddinggemma-300m");
golden_dense_dtype!(gemma3_300m_f16, "google/embeddinggemma-300m", DType::F16);
golden_dense_dtype!(gemma3_300m_bf16, "google/embeddinggemma-300m", DType::BF16);
