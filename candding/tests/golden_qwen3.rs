#[macro_use]
mod support;

use candding::CanddingError;
use candding::DType;
use candding::TextEmbedding;
use support::Tolerance;

golden_dense!(qwen3_0_6b, "Qwen/Qwen3-Embedding-0.6B");
golden_dense_dtype_accel!(qwen3_0_6b_f16, "Qwen/Qwen3-Embedding-0.6B", DType::F16);
golden_dense_dtype!(qwen3_0_6b_bf16, "Qwen/Qwen3-Embedding-0.6B", DType::BF16);
