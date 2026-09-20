use super::*;
use crate::multi_vector::ScoreReduction;

/// `BAAI/bge-m3` is the first entry this registry carries (Phase 4a Part 2); Part 1's own
/// `the_entry_array_is_still_empty` predicted this exact test would replace it once a real entry landed.
#[test]
fn bge_m3_is_registered_with_its_own_measured_shape() {
  let all = all();
  assert_eq!(all.len(), 1, "{all:?}");
  let descriptor = lookup("BAAI/bge-m3").expect("BAAI/bge-m3 must be registered");
  assert_eq!(descriptor.id, "BAAI/bge-m3");
  assert_eq!(descriptor.head, crate::models::MultiVectorHead::M3Colbert);
  assert!(
    !descriptor.keeps_cls_row,
    "bge-m3's own head drops the classification row"
  );
  assert_eq!(descriptor.projection_in, 1024);
  assert_eq!(descriptor.projection_out, 1024);
  assert!(
    descriptor.projection_bias,
    "colbert_linear.pt carries a bias"
  );
  assert!(descriptor.normalize);
  assert_eq!(
    descriptor.score_reduction,
    ScoreReduction::MeanByQueryLength
  );
  assert_eq!(descriptor.phase, 4);
}

/// Case-insensitive lookup, mirroring `registry::sparse`'s own tests for the dense and sparse catalogs.
#[test]
fn lookup_is_case_insensitive() {
  assert!(lookup("baai/BGE-M3").is_some());
  assert!(lookup("nonexistent/model").is_none());
}

#[test]
fn by_phase_finds_it_under_four_and_nowhere_else() {
  assert_eq!(by_phase(4).len(), 1);
  assert!(by_phase(3).is_empty());
}

/// `BAAI/bge-m3`'s own multi-vector entry has no `accel_only_dtypes` yet (empty array in the entry literal), so
/// this must report `false` for every dtype until a real golden run measures otherwise, the same way the sparse
/// sibling's own F16 accelerator-only status was earned by a real CPU panic and a real Metal pass rather than
/// assumed from the dense entry's own numbers.
#[test]
fn dtype_needs_accelerator_defaults_to_false_until_measured() {
  assert!(!dtype_needs_accelerator(
    "BAAI/bge-m3",
    candle_core::DType::F16
  ));
}
