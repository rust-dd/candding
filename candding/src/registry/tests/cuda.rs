//! The CUDA column as `cuda.yml` run 37127370028, the full sweep, left it on a T4.

use super::cells::every_entry;
use super::*;

const RUN: &str = "run 37127370028";

/// The entries the sweep verified nothing for on CUDA: no F32 or F16 module of theirs passed, or none ran.
const T4_UNVERIFIED: [(&str, &str); 7] = [
  ("dense", "Qwen/Qwen3-Embedding-8B"),
  ("dense", "google/embeddinggemma-300m"),
  ("sparse", "naver/splade-code-06B"),
  ("multi-vector", "jinaai/jina-colbert-v2"),
  ("rerank", "Qwen/Qwen3-Reranker-4B"),
  ("rerank", "Qwen/Qwen3-Reranker-8B"),
  ("rerank", "jinaai/jina-reranker-v2-base-multilingual"),
];

/// The F32 or F16 cells the sweep left untested in an entry it verified: F32 over its ceiling, F16 failing.
const T4_MISSES: [(&str, &str, DType); 4] = [
  ("dense", "Qwen/Qwen3-Embedding-4B", DType::F32),
  ("dense", "jinaai/jina-embeddings-v2-base-de", DType::F16),
  ("dense", "jinaai/jina-embeddings-v2-base-zh", DType::F16),
  ("rerank", "Qwen/Qwen3-Reranker-0.6B", DType::F16),
];

fn refused_everywhere(row: BackendSupport) -> bool {
  row.cpu == Support::Unsupported && row.metal == Support::Unsupported
}

#[test]
fn the_sweep_verifies_f32_and_f16_where_they_passed_and_leaves_bf16_untested() {
  let mut verified = 0;
  for (catalog, cells) in every_entry() {
    let no_axis = cells.backends.cuda == Support::NotApplicable;
    if no_axis || T4_UNVERIFIED.contains(&(catalog, cells.id)) {
      continue;
    }
    verified += 1;
    assert_eq!(
      cells.backends.cuda,
      Support::Verified,
      "{catalog} {}",
      cells.id
    );
    for (dtype, row) in [
      (DType::F32, cells.rows.f32),
      (DType::F16, cells.rows.f16),
      (DType::BF16, cells.rows.bf16),
    ] {
      let expected = if refused_everywhere(row) {
        Support::Unsupported
      } else if dtype == DType::BF16 || T4_MISSES.contains(&(catalog, cells.id, dtype)) {
        Support::Untested
      } else {
        Support::Verified
      };
      assert_eq!(row.cuda, expected, "{catalog} {} {dtype:?}", cells.id);
    }
  }
  assert_eq!(verified, 35 + 6 + 4 + 8 - T4_UNVERIFIED.len() - 1);
}

#[test]
fn every_entry_the_sweep_did_not_verify_reads_untested_on_cuda() {
  let mut others = 0;
  for (catalog, cells) in every_entry() {
    let no_axis = cells.backends.cuda == Support::NotApplicable;
    if !no_axis && !T4_UNVERIFIED.contains(&(catalog, cells.id)) {
      continue;
    }
    others += 1;
    assert!(
      no_axis || cells.backends.cuda == Support::Untested,
      "{catalog} {}",
      cells.id
    );
    for row in [cells.rows.f32, cells.rows.f16, cells.rows.bf16] {
      let expected = if no_axis {
        Support::NotApplicable
      } else if refused_everywhere(row) {
        Support::Unsupported
      } else {
        Support::Untested
      };
      assert_eq!(row.cuda, expected, "{catalog} {}: {row:?}", cells.id);
    }
  }
  assert_eq!(others, T4_UNVERIFIED.len() + 1);
}

#[test]
fn every_cuda_exception_names_the_sweep_and_why_its_cell_stayed_untested() {
  let mut found = 0;
  for (catalog, cells) in every_entry() {
    for exception in cells
      .exceptions
      .iter()
      .filter(|e| e.backend == Backend::Cuda)
    {
      found += 1;
      let (dtype, reason) = (exception.dtype, exception.reason);
      assert!(
        !T4_UNVERIFIED.contains(&(catalog, cells.id)),
        "{catalog} {}",
        cells.id
      );
      assert_eq!(exception.status, Support::Untested);
      assert!(reason.contains(RUN), "{reason}");
      let expected = match dtype {
        DType::BF16 => "sm_75",
        DType::F32 => "ceiling",
        _ => "F16",
      };
      assert!(
        reason.contains(expected),
        "{catalog} {} {dtype:?}: {reason}",
        cells.id
      );
      assert_eq!(
        dtype == DType::BF16,
        !T4_MISSES.contains(&(catalog, cells.id, dtype)),
        "{catalog} {} {dtype:?}",
        cells.id
      );
    }
  }
  // Splade's and bge-m3's multi-vector BF16 are refused everywhere, so neither takes the BF16 exception.
  assert_eq!(
    found,
    35 + 6 + 4 + 8 - T4_UNVERIFIED.len() - 1 - 2 + T4_MISSES.len()
  );
}
