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

/// The golden-run outcome, measured rather than assumed: F32 real and `Verified` on both backends; F16 and BF16
/// both `Unsupported` everywhere, a different resolution from the sparse sibling's own F16 (`accel_only_dtypes`)
/// because this head's own numbers miss the tolerance on *both* devices rather than clearing Metal — see
/// `BGE_M3_MULTI_VECTOR`'s own doc comment for the exact commands and figures.
#[test]
fn the_golden_run_outcome_is_recorded_accurately() {
  let descriptor = lookup("BAAI/bge-m3").unwrap();
  assert_eq!(descriptor.backends.cpu, crate::registry::Support::Verified);
  assert_eq!(
    descriptor.backends.metal,
    crate::registry::Support::Verified
  );
  assert_eq!(descriptor.backends.cuda, crate::registry::Support::Untested);
  assert_eq!(descriptor.dtypes.f32, crate::registry::Support::Verified);
  assert_eq!(
    descriptor.dtypes.f16,
    crate::registry::Support::Unsupported,
    "F16 misses the row-content tolerance on both the processor and the accelerator"
  );
  assert_eq!(
    descriptor.dtypes.bf16,
    crate::registry::Support::Unsupported,
    "BF16 misses the row-content tolerance on the accelerator; the processor refuses it unconditionally"
  );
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

/// `BAAI/bge-m3`'s own multi-vector entry carries no `accel_only_dtypes`: F16 fails on both devices rather than
/// clearing one of them, so there is no accelerator-only dtype for this field to name (`Unsupported` already
/// covers "fails everywhere," the same distinction `registry::sparse::NAVER_SPLADE_CODE_06B`'s own F16 makes
/// against `registry::sparse::BGE_M3_SPARSE`'s).
#[test]
fn dtype_needs_accelerator_is_false_because_nothing_is_accelerator_only_here() {
  assert!(!dtype_needs_accelerator(
    "BAAI/bge-m3",
    candle_core::DType::F16
  ));
}

/// No catalog entry may be left `Pending`: this milestone's own commit is the one whose golden runs prove the
/// flip, the multi-vector registry's own counterpart of
/// `registry::tests::sparse::invariants::every_registered_sparse_entry_has_already_flipped_past_pending`.
#[test]
fn every_registered_multi_vector_entry_has_already_flipped_past_pending() {
  for d in all() {
    assert_ne!(
      d.backends.cpu,
      crate::registry::Support::Pending,
      "{}",
      d.id
    );
    assert_ne!(
      d.backends.metal,
      crate::registry::Support::Pending,
      "{}",
      d.id
    );
    assert_ne!(
      d.backends.cuda,
      crate::registry::Support::Pending,
      "{}",
      d.id
    );
    for status in [d.dtypes.f32, d.dtypes.f16, d.dtypes.bf16] {
      assert_ne!(status, crate::registry::Support::Pending, "{}", d.id);
    }
  }
}
