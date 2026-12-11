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

golden_sparse!(gte_multilingual, "Alibaba-NLP/gte-multilingual-base");
golden_sparse_dtype!(
  gte_multilingual_f16,
  "Alibaba-NLP/gte-multilingual-base",
  DType::F16
);
golden_sparse_dtype!(
  gte_multilingual_bf16,
  "Alibaba-NLP/gte-multilingual-base",
  DType::BF16
);

golden_sparse!(splade_code, "naver/splade-code-06B");
golden_sparse_dtype!(splade_code_f16, "naver/splade-code-06B", DType::F16);
golden_sparse_dtype!(splade_code_bf16, "naver/splade-code-06B", DType::BF16);

golden_sparse!(minicoil, "jinaai/jina-embeddings-v2-small-en");
golden_sparse_dtype!(
  minicoil_f16,
  "jinaai/jina-embeddings-v2-small-en",
  DType::F16
);
golden_sparse_dtype!(
  minicoil_bf16,
  "jinaai/jina-embeddings-v2-small-en",
  DType::BF16
);

golden_sparse!(bm42, "sentence-transformers/all-MiniLM-L6-v2");
golden_sparse_dtype!(
  bm42_f16,
  "sentence-transformers/all-MiniLM-L6-v2",
  DType::F16
);
golden_sparse_dtype!(
  bm42_bf16,
  "sentence-transformers/all-MiniLM-L6-v2",
  DType::BF16
);

/// Hand-written: no other entry's reference has a measured single-vs-batch figure for `golden_sparse!` to carry.
mod splade_code_batch_tolerance {
  use super::*;

  /// The reference's own alone-versus-batched drift reaches 1.335591e-4, from padding at the pooling arg-max.
  const SINGLE_VS_BATCH_MAX_ABS: f32 = 2e-4;

  /// An empty vector against itself proves nothing.
  fn non_empty_texts() -> Vec<String> {
    support::load_inputs()
      .into_iter()
      .filter(|item| item.name != "empty")
      .map(|item| item.text)
      .collect()
  }

  #[test]
  #[cfg_attr(not(feature = "model-tests"), ignore)]
  fn single_matches_batch_within_the_measured_full_precision_tolerance() {
    // Reuses `splade_code`'s cached model rather than holding a second copy.
    let model = splade_code::model();
    let texts = non_empty_texts();
    let batched = model.embed(&texts, Some(texts.len())).unwrap();
    // jaccard and cosine stay at the full-precision columns; only `max_abs` is loosened.
    let tol = support::SparseTolerance {
      jaccard: 1.0,
      cosine: 0.9999,
      max_abs: SINGLE_VS_BATCH_MAX_ABS,
    };
    for (i, text) in texts.iter().enumerate() {
      let alone = model.embed(std::slice::from_ref(text), None).unwrap();
      support::assert_sparse_close(
        &format!("naver/splade-code-06B single-vs-batch[{i}]"),
        &batched[i],
        &alone[0],
        &tol,
      );
    }
  }
}
