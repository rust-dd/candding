#[macro_use]
mod support;

use candding::CanddingError;
use candding::DType;
use candding::TextEmbedding;
use support::Tolerance;

golden_dense_dtype_accel!(qwen3_8b_bf16, "Qwen/Qwen3-Embedding-8B", DType::BF16);
golden_dense_dtype_accel!(qwen3_8b_f16, "Qwen/Qwen3-Embedding-8B", DType::F16);
