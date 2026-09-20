use candle_core::DType;

use super::*;

/// This part of Phase 4a registers the type, trait, registry surface and scoring only — no checkpoint has
/// earned a place in this catalog yet. Pinning every entry point at empty/`None` means the commit that adds
/// `BAAI/bge-m3`'s own entry has to change this test by name rather than the array silently growing unnoticed,
/// the same forcing function `registry::sparse::tests::three_of_the_six_sparse_entries_carry_the_spec_values`'s
/// own `sparse::all().len() == 6` gives that catalog.
#[test]
fn the_entry_array_is_still_empty() {
  assert!(all().is_empty());
  assert!(by_phase(4).is_empty());
  assert!(lookup("BAAI/bge-m3").is_none());
  assert!(lookup("colbert-ir/colbertv2.0").is_none());
  assert!(!dtype_needs_accelerator("BAAI/bge-m3", DType::F16));
}
