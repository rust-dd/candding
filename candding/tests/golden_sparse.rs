#[macro_use]
mod support;

use candding::CanddingError;
use candding::DType;
use candding::SparseEmbedding;
use candding::SparseTextEmbedding;

golden_sparse!(splade, "prithivida/Splade_PP_en_v1");
golden_sparse_dtype!(splade_f16, "prithivida/Splade_PP_en_v1", DType::F16);
golden_sparse_dtype!(splade_bf16, "prithivida/Splade_PP_en_v1", DType::BF16);

golden_sparse!(bge_m3, "BAAI/bge-m3");
golden_sparse_dtype!(bge_m3_f16, "BAAI/bge-m3", DType::F16);
golden_sparse_dtype!(bge_m3_bf16, "BAAI/bge-m3", DType::BF16);
