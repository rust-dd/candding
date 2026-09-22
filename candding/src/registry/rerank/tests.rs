use candle_core::DType;

use super::*;

/// This part lays the type, trait, registry surface and pair tokenization only — no checkpoint has earned a
/// place in this catalog yet. Pinning every entry point at empty/`None` means the commit that adds the first
/// real entry has to change this test by name rather than the array silently growing unnoticed, the same
/// forcing function `registry::multi_vector::tests::the_entry_array_is_still_empty` already gives that catalog
/// and `registry::sparse::tests`' own count assertion gives that one.
#[test]
fn the_entry_array_is_still_empty() {
  assert!(all().is_empty());
  assert!(by_phase(5).is_empty());
  assert!(lookup("cross-encoder/ms-marco-MiniLM-L6-v2").is_none());
  assert!(lookup("BAAI/bge-reranker-base").is_none());
  assert!(lookup("BAAI/bge-reranker-v2-m3").is_none());
  assert!(lookup("jinaai/jina-reranker-v1-tiny-en").is_none());
  assert!(!dtype_needs_accelerator(
    "cross-encoder/ms-marco-MiniLM-L6-v2",
    DType::F16
  ));
}
