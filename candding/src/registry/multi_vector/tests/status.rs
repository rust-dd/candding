//! Per-entry backend and dtype verification status, split out of `tests/mod.rs` once `jinaai/jina-colbert-v2`'s
//! own addition pushed that file toward the house 300-line cap — nothing here changed, only moved.

use super::*;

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

/// The two Stanford-ColBERT-style entries both pass every dtype's golden suite on both devices — computed on
/// every cell but the one `resolve_dtype` refuses outright, a cleaner outcome than `BAAI/bge-m3`'s own head,
/// measured rather than assumed to match it: `colbertv2.rs`'s and `answerai_colbert_small.rs`'s own doc comments
/// name the exact commands and timings for each of the twelve modules (six per entry) this asserts the recorded
/// outcome of.
#[test]
fn both_stanford_colbert_entries_pass_every_dtype_on_both_devices() {
  for id in [
    "colbert-ir/colbertv2.0",
    "answerdotai/answerai-colbert-small-v1",
  ] {
    let descriptor = lookup(id).unwrap();
    assert_eq!(
      descriptor.backends.cpu,
      crate::registry::Support::Verified,
      "{id}"
    );
    assert_eq!(
      descriptor.backends.metal,
      crate::registry::Support::Verified,
      "{id}"
    );
    assert_eq!(
      descriptor.backends.cuda,
      crate::registry::Support::Untested,
      "{id}"
    );
    for (label, status) in [
      ("f32", descriptor.dtypes.f32),
      ("f16", descriptor.dtypes.f16),
      ("bf16", descriptor.dtypes.bf16),
    ] {
      assert_eq!(status, crate::registry::Support::Verified, "{id} {label}");
    }
  }
}

/// `jinaai/jina-colbert-v2` passes every dtype's golden suite on both devices too — the same clean sweep both
/// `StanfordColbert` entries' own doc comments name, measured rather than assumed to match them:
/// `jina_colbert_v2.rs`'s own doc comment names the exact commands and timings for each of the fourteen modules
/// (six F32 tests plus four each for F16/BF16) this asserts the recorded outcome of.
#[test]
fn jina_colbert_v2_passes_every_dtype_on_both_devices() {
  let descriptor = lookup("jinaai/jina-colbert-v2").unwrap();
  assert_eq!(descriptor.backends.cpu, crate::registry::Support::Verified);
  assert_eq!(
    descriptor.backends.metal,
    crate::registry::Support::Verified
  );
  assert_eq!(descriptor.backends.cuda, crate::registry::Support::Untested);
  for (label, status) in [
    ("f32", descriptor.dtypes.f32),
    ("f16", descriptor.dtypes.f16),
    ("bf16", descriptor.dtypes.bf16),
  ] {
    assert_eq!(status, crate::registry::Support::Verified, "{label}");
  }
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
