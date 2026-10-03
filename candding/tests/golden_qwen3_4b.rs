#[macro_use]
mod support;

use candding::CanddingError;
use candding::DType;
use candding::TextEmbedding;
use support::Tolerance;

golden_dense!(qwen3_4b, "Qwen/Qwen3-Embedding-4B");
golden_dense_dtype_accel!(qwen3_4b_f32, "Qwen/Qwen3-Embedding-4B", DType::F32);
// F16 is accelerator-only on the 0.6B's CPU miss.
golden_dense_dtype!(qwen3_4b_f16, "Qwen/Qwen3-Embedding-4B", DType::F16);
golden_dense_dtype!(qwen3_4b_bf16, "Qwen/Qwen3-Embedding-4B", DType::BF16);
