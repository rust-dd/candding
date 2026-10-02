//! The CUDA column of all four catalogs: what `cuda.yml` run 37064946550 left on an NVIDIA T4 for the entries CI
//! tests, and `untested` everywhere else unless the dtype is refused on every device or there is no device axis.

use super::cells::every_entry;
use super::*;

/// The entries `ci.yml`'s `test-cpu` runs, by catalog: the run passed their F32 and F16 modules on the T4.
pub(super) const T4_RUN: [(&str, &str); 15] = [
  ("dense", "BAAI/bge-small-en-v1.5"),
  ("dense", "sentence-transformers/all-MiniLM-L6-v2"),
  ("dense", "Qwen/Qwen3-Embedding-0.6B"),
  ("dense", "intfloat/multilingual-e5-small"),
  ("dense", "sentence-transformers/all-mpnet-base-v2"),
  ("dense", "jinaai/jina-embeddings-v2-small-en"),
  ("dense", "jinaai/jina-embeddings-v2-base-en"),
  ("dense", "nomic-ai/nomic-embed-text-v1.5"),
  ("dense", "Alibaba-NLP/gte-modernbert-base"),
  ("dense", "Alibaba-NLP/gte-base-en-v1.5"),
  ("sparse", "prithivida/Splade_PP_en_v1"),
  ("sparse", "jinaai/jina-embeddings-v2-small-en"),
  ("sparse", "sentence-transformers/all-MiniLM-L6-v2"),
  ("rerank", "cross-encoder/ms-marco-MiniLM-L6-v2"),
  ("rerank", "jinaai/jina-reranker-v1-tiny-en"),
];

/// The one entry of the run whose F16 and BF16 the registry refuses on every device: its modules for them only
/// checked that the builder refuses, so those cells keep reading `unsupported`.
const REFUSED_HALF: (&str, &str) = ("sparse", "prithivida/Splade_PP_en_v1");

#[test]
fn the_t4_run_verifies_cuda_f32_and_f16_and_leaves_bf16_untested() {
  let ran: Vec<_> = every_entry()
    .into_iter()
    .filter(|(catalog, cells)| T4_RUN.contains(&(*catalog, cells.id)))
    .collect();
  assert_eq!(ran.len(), T4_RUN.len());
  for (catalog, cells) in ran {
    let (refused, rows) = ((catalog, cells.id) == REFUSED_HALF, cells.rows);
    let (half, bf16) = match refused {
      true => (Support::Unsupported, Support::Unsupported),
      false => (Support::Verified, Support::Untested),
    };
    assert_eq!(
      (
        cells.backends.cuda,
        rows.f32.cuda,
        rows.f16.cuda,
        rows.bf16.cuda
      ),
      (Support::Verified, Support::Verified, half, bf16),
      "{catalog} {}",
      cells.id
    );
  }
}

#[test]
fn every_entry_the_t4_run_did_not_reach_reads_untested_on_cuda() {
  let mut others = 0;
  for (catalog, cells) in every_entry() {
    if T4_RUN.contains(&(catalog, cells.id)) {
      continue;
    }
    others += 1;
    let no_axis = cells.backends.cuda == Support::NotApplicable;
    assert!(
      no_axis || cells.backends.cuda == Support::Untested,
      "{catalog} {}",
      cells.id
    );
    for row in [cells.rows.f32, cells.rows.f16, cells.rows.bf16] {
      let expected = if no_axis {
        Support::NotApplicable
      } else if row.cpu == Support::Unsupported && row.metal == Support::Unsupported {
        Support::Unsupported
      } else {
        Support::Untested
      };
      assert_eq!(row.cuda, expected, "{catalog} {}: {row:?}", cells.id);
    }
  }
  assert_eq!(others, 35 + 6 + 4 + 8 - T4_RUN.len());
}

#[test]
fn every_cuda_exception_is_the_t4_runs_bf16_one_and_names_its_kernel_limit() {
  let mut found = 0;
  for (catalog, cells) in every_entry() {
    for exception in cells
      .exceptions
      .iter()
      .filter(|e| e.backend == Backend::Cuda)
    {
      found += 1;
      assert!(
        T4_RUN.contains(&(catalog, cells.id)),
        "{catalog} {}",
        cells.id
      );
      assert_eq!(
        (exception.dtype, exception.status),
        (DType::BF16, Support::Untested)
      );
      let reason = exception.reason;
      assert!(
        reason.contains("run 37064946550") && reason.contains("sm_75"),
        "{reason}"
      );
    }
  }
  assert_eq!(
    found,
    T4_RUN.len() - 1,
    "every entry of the run but REFUSED_HALF"
  );
}
