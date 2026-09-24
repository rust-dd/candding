#[macro_use]
mod support;

use candding::CanddingError;
use candding::DType;
use candding::TextEmbedding;
use support::Tolerance;

golden_dense!(qwen3_0_6b, "Qwen/Qwen3-Embedding-0.6B");
// candle's CPU f16 matmul accumulates in f16 and drifts to cosine 0.9971 on the one-token fixture, under the F16
// column's 0.998 floor. The entry marks the dtype accelerator-only, so this module asserts the builder's refusal
// on the CPU and compares vectors on Metal.
golden_dense_dtype!(qwen3_0_6b_f16, "Qwen/Qwen3-Embedding-0.6B", DType::F16);
golden_dense_dtype!(qwen3_0_6b_bf16, "Qwen/Qwen3-Embedding-0.6B", DType::BF16);
