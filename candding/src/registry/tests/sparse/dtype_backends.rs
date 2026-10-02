//! Each sparse entry's per-device dtype rows, read through the registry's public `lookup` rather than the
//! derivation's own code: the rows `list-models`, `describe`, `models.json` and the sparse builder all read.

use candle_core::DType;

use crate::registry::BackendSupport;
use crate::registry::Support;
use crate::registry::sparse;

/// Refused on the processor, verified on Metal, never run on CUDA.
const ACCELERATOR_ONLY: BackendSupport = BackendSupport {
  cpu: Support::Unsupported,
  metal: Support::Verified,
  cuda: Support::Untested,
};

const UNSUPPORTED_EVERYWHERE: BackendSupport = BackendSupport {
  cpu: Support::Unsupported,
  metal: Support::Unsupported,
  cuda: Support::Unsupported,
};

const VERIFIED: BackendSupport = BackendSupport {
  cpu: Support::Verified,
  metal: Support::Verified,
  cuda: Support::Untested,
};

/// Phase 3b Part 2's own decision, quoted from the design document: bge-m3's own Metal F16 run clears every
/// non-whitespace fixture at worst 1.2e-3 against a 5e-3 ceiling, so its F16 becomes accelerator-only and
/// `Verified` there; SPLADE's own Metal F16 run misses that same ceiling on two of nine fixtures (6.68e-3,
/// 5.09e-3), so its F16 stays `Unsupported` on every device. The split recovers one model's status, not both.
#[test]
fn bge_m3_sparse_f16_is_accelerator_only_and_splade_f16_stays_unsupported_everywhere() {
  let splade = sparse::lookup("prithivida/Splade_PP_en_v1").expect("registered");
  assert_eq!(splade.dtype_backends.f16, UNSUPPORTED_EVERYWHERE);
  for dtype in [DType::F32, DType::F16, DType::BF16] {
    assert!(
      !sparse::dtype_needs_accelerator(&splade.id, dtype),
      "{dtype:?}"
    );
  }

  let bge_m3 = sparse::lookup("BAAI/bge-m3").expect("registered");
  assert_eq!(bge_m3.dtype_backends.f16, ACCELERATOR_ONLY);
  assert_eq!(bge_m3.dtype_backends.f32, VERIFIED);
  assert!(sparse::dtype_needs_accelerator(&bge_m3.id, DType::F16));
  assert!(!sparse::dtype_needs_accelerator(&bge_m3.id, DType::F32));
  // Refused on the processor for every entry, verified on Metal for this one.
  assert!(sparse::dtype_needs_accelerator(&bge_m3.id, DType::BF16));

  assert!(!sparse::dtype_needs_accelerator(
    "an-id-the-registry-does-not-carry",
    DType::F16
  ));
}

/// The MiniCOIL entry keeps its encoder's repository id, which the dense catalog also registers: the sparse row's
/// F16 is accelerator-only (five of nine fixtures miss the 5e-3 ceiling on the processor, `minicoil.rs`'s own
/// sweep), while the dense entry for the same id computes F16 on the processor. Each catalog's row comes from its
/// own entry, never from the other catalog's.
#[test]
fn minicoil_f16_is_accelerator_only_in_the_sparse_registry_and_not_in_the_dense_one() {
  let minicoil = sparse::lookup("jinaai/jina-embeddings-v2-small-en").expect("registered");
  assert_eq!(minicoil.dtype_backends.f16, ACCELERATOR_ONLY);
  assert_eq!(minicoil.dtype_backends.f32, VERIFIED);
  let dense =
    crate::registry::dense::lookup("jinaai/jina-embeddings-v2-small-en").expect("registered");
  assert_eq!(dense.dtype_backends.f16, VERIFIED);
}

/// Nothing else pins `naver/splade-code-06B`'s own statuses: without this, a well-meant edit that flipped this
/// entry's `f16` or `bf16` to `Verified` would pass every other test and fail only a 36-minute golden run nobody
/// triggers on the CI path this entry is deliberately excluded from (`registry::sparse::NAVER_SPLADE_CODE_06B`'s
/// own comment on its licence).
#[test]
fn splade_code_f16_and_bf16_stay_unsupported_everywhere_and_f32_is_verified() {
  let splade_code = sparse::lookup("naver/splade-code-06B").expect("registered");
  assert_eq!(splade_code.dtype_backends.f32, VERIFIED);
  assert_eq!(splade_code.dtype_backends.f16, UNSUPPORTED_EVERYWHERE);
  assert_eq!(splade_code.dtype_backends.bf16, UNSUPPORTED_EVERYWHERE);
  for dtype in [DType::F32, DType::F16, DType::BF16] {
    assert!(
      !sparse::dtype_needs_accelerator(&splade_code.id, dtype),
      "{dtype:?}"
    );
  }
}
