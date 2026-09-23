//! Per-entry backend and dtype verification status, split out of `tests/mod.rs` once `jinaai/jina-colbert-v2`'s
//! own addition pushed that file toward the house 300-line cap. Dtype statuses are read as the per-device rows the
//! descriptor carries.

use super::*;
use crate::registry::BackendSupport;
use crate::registry::Support;

/// Verified on the processor and on Metal, never run on CUDA.
const VERIFIED: BackendSupport = BackendSupport {
  cpu: Support::Verified,
  metal: Support::Verified,
  cuda: Support::Untested,
};

/// Verified on Metal, never run on CUDA, refused on the processor: candle has no CPU BF16 matmul for any model.
const VERIFIED_BF16: BackendSupport = BackendSupport {
  cpu: Support::Unsupported,
  metal: Support::Verified,
  cuda: Support::Untested,
};

const UNSUPPORTED_EVERYWHERE: BackendSupport = BackendSupport {
  cpu: Support::Unsupported,
  metal: Support::Unsupported,
  cuda: Support::Unsupported,
};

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
  assert_eq!(descriptor.dtype_backends.f32, VERIFIED);
  assert_eq!(
    descriptor.dtype_backends.f16, UNSUPPORTED_EVERYWHERE,
    "F16 misses the row-content tolerance on both the processor and the accelerator"
  );
  assert_eq!(
    descriptor.dtype_backends.bf16, UNSUPPORTED_EVERYWHERE,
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
    assert_eq!(descriptor.dtype_backends.f32, VERIFIED, "{id} f32");
    assert_eq!(descriptor.dtype_backends.f16, VERIFIED, "{id} f16");
    assert_eq!(descriptor.dtype_backends.bf16, VERIFIED_BF16, "{id} bf16");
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
  assert_eq!(descriptor.dtype_backends.f32, VERIFIED);
  assert_eq!(descriptor.dtype_backends.f16, VERIFIED);
  assert_eq!(descriptor.dtype_backends.bf16, VERIFIED_BF16);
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
    for row in [
      d.dtype_backends.f32,
      d.dtype_backends.f16,
      d.dtype_backends.bf16,
    ] {
      for status in [row.cpu, row.metal, row.cuda] {
        assert_ne!(status, crate::registry::Support::Pending, "{}", d.id);
      }
    }
  }
}
