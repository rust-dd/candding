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

/// `naver/splade-code-06B`'s own single-vs-batch check, hand-written rather than folded into `golden_sparse!`:
/// `SparseTolerance` has no `single_vs_batch` column of its own, and this model is the one entry whose reference
/// carries a measured, honestly-larger-than-1e-5 figure for it
/// (`registry::sparse::NAVER_SPLADE_CODE_06B`'s own doc comment states the two measurements this ceiling comes
/// from). Threading a new column through the shared macro would apply an untested number to the other two
/// entries' own golden runs instead of leaving them exactly as measured, so this is a standalone test scoped to
/// the one model that needs it.
mod splade_code_batch_tolerance {
  use super::*;

  /// Measured on this exact checkpoint at full precision (`uv run --project scripts` over the cached weights,
  /// the reference's own 9-fixture alone-vs-batched comparison, transcript in `registry::sparse`'s own entry
  /// comment and in the milestone's report): 1.335591e-4. This is candding's own ceiling for the same
  /// comparison, not that command's output directly — measured separately, below — with headroom over
  /// whichever of the two (the reference's own full-precision noise, or candding's own) turns out larger, since
  /// both share one root cause (this checkpoint's own sensitivity to padding at the pooling arg-max) and neither
  /// is a port defect.
  const SINGLE_VS_BATCH_MAX_ABS: f32 = 2e-4;

  /// The empty fixture is excluded, matching `.superpowers/sdd/phase-3b-batch-noise.md`'s own methodology
  /// ("over the eight fixtures that succeed alone"): comparing an empty vector against itself is trivially zero
  /// and proves nothing about this ceiling.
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
    // Reuses `splade_code`'s own cached model rather than building a second copy: that module's `OnceLock`
    // already holds one `naver/splade-code-06B` for the process lifetime, and a second, independently built copy
    // would sit beside it unused once this test finishes, unaccounted for in the justfile's own memory reasoning.
    let model = splade_code::model();
    let texts = non_empty_texts();
    let batched = model.embed(&texts, Some(texts.len())).unwrap();
    // jaccard and cosine are `SparseTolerance::F32_CPU`/`F32_ACCEL`'s own values, not a separately chosen pair:
    // this test compares candding against itself, alone-encoded versus batched, so it has no measured reason to
    // allow less agreement on which indices are non-zero or on direction than the full-precision reference
    // comparison already requires everywhere else in this suite. Only `max_abs` is loosened, and only by the
    // headroom `SINGLE_VS_BATCH_MAX_ABS` documents above.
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
