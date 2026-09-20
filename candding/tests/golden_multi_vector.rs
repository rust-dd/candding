#[macro_use]
mod support;

use candding::CanddingError;
use candding::DType;
use candding::MultiVectorEmbedding;
use candding::MultiVectorTextEmbedding;

golden_multi_vector!(bge_m3, "BAAI/bge-m3");
golden_multi_vector_dtype!(bge_m3_f16, "BAAI/bge-m3", DType::F16);
golden_multi_vector_dtype!(bge_m3_bf16, "BAAI/bge-m3", DType::BF16);
