//! `RerankEntry::cell_exceptions`: each one a real dtype, a reason, one per cell, and a status the derivation alone
//! would not give, so an exception always decides its cell and never restates the rules; and on
//! `Qwen/Qwen3-Reranker-4B` itself, both states its pending runs can leave reach the descriptor.

use super::*;
use crate::registry::Backend;
use crate::registry::CellException;
use crate::registry::DtypeBackendSupport;
use crate::registry::DtypeSupport;
use crate::registry::rerank::entry::RerankEntry;
use crate::registry::rerank::qwen3_reranker::QWEN3_RERANKER_4B;

fn cell(rows: &DtypeBackendSupport, dtype: DType, backend: Backend) -> Support {
  rows.row(dtype).get(backend)
}

/// Every exception of every registered entry names F32, F16 or BF16, gives a reason, is the only one for its cell,
/// changes that cell from what the derivation alone gives, and reaches the descriptor.
#[test]
fn every_cell_exception_takes_effect() {
  for entry in ENTRIES {
    let backends = BackendSupport {
      cpu: entry.cpu,
      metal: entry.metal,
      cuda: entry.cuda,
    };
    let derived = DtypeBackendSupport::derive(backends, entry.dtypes, entry.accel_only_dtypes);
    let described = entry.descriptor().dtype_backends;
    let mut seen = Vec::new();
    for exception in entry.cell_exceptions {
      let (id, dtype, backend) = (entry.id, exception.dtype, exception.backend);
      assert!(
        matches!(dtype, DType::F32 | DType::F16 | DType::BF16),
        "{id}: {exception:?} names no catalog dtype"
      );
      assert!(
        !exception.reason.trim().is_empty(),
        "{id}: {exception:?} gives no reason"
      );
      assert!(
        !seen.contains(&(dtype, backend)),
        "{id}: two exceptions for {dtype:?} on {backend:?}"
      );
      seen.push((dtype, backend));
      assert_ne!(
        cell(&derived, dtype, backend),
        exception.status,
        "{id}: {exception:?} restates what the derivation already gives"
      );
      assert_eq!(
        cell(&described, dtype, backend),
        exception.status,
        "{id}: {exception:?} does not reach the descriptor"
      );
    }
  }
}

const METAL_F32_UNRUN: CellException = CellException {
  dtype: DType::F32,
  backend: Backend::Metal,
  status: Support::Untested,
  reason: "the Metal F32 load did not fit the machine",
};

const METAL_F32_MISSED: CellException = CellException {
  dtype: DType::F32,
  backend: Backend::Metal,
  status: Support::Unsupported,
  reason: "the Metal F32 run crossed the 1e-4 ceiling",
};

fn row(cpu: Support, metal: Support, cuda: Support) -> BackendSupport {
  BackendSupport { cpu, metal, cuda }
}

/// The two states the 4B's pending runs can leave, each recorded on the registered entry with one exception: the
/// processor's F32 run passes while the Metal F32 load stays refused for memory, or the Metal F32 run crosses its
/// ceiling while the processor's F32 run is still pending. BF16 stays verified on Metal and F16 refused everywhere.
#[test]
fn both_states_the_4b_runs_can_leave_reach_its_descriptor() {
  let (verified, pending, untested, unsupported) = (
    Support::Verified,
    Support::Pending,
    Support::Untested,
    Support::Unsupported,
  );
  let registered = QWEN3_RERANKER_4B.descriptor().dtype_backends;
  let cpu_passed = RerankEntry {
    cpu: verified,
    dtypes: DtypeSupport {
      f32: verified,
      ..QWEN3_RERANKER_4B.dtypes
    },
    cell_exceptions: &[METAL_F32_UNRUN],
    ..QWEN3_RERANKER_4B
  };
  let rows = cpu_passed.descriptor().dtype_backends;
  assert_eq!(rows.f32, row(verified, untested, untested));
  assert_eq!((rows.f16, rows.bf16), (registered.f16, registered.bf16));
  let metal_missed = RerankEntry {
    cell_exceptions: &[METAL_F32_MISSED],
    ..QWEN3_RERANKER_4B
  };
  let rows = metal_missed.descriptor().dtype_backends;
  assert_eq!(rows.f32, row(pending, unsupported, untested));
  assert_eq!((rows.f16, rows.bf16), (registered.f16, registered.bf16));
}
