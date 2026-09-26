//! `RerankEntry::cell_exceptions`: each one a real dtype, a reason, one per cell, a status the derivation alone
//! would not give, a state a run can leave one cell in, `Untested`, `Unsupported` or `Pending` on the processor or
//! Metal, and never a processor refusal `accel_only_dtypes` can state, so an exception always decides its cell, never
//! restates the rules, never writes a `Verified` cell and never holds a fact the entry's own fields already hold; on
//! `Qwen/Qwen3-Reranker-4B` itself, both states its pending runs can leave reach the descriptor; and
//! `dtype_needs_accelerator` answers from the rows exceptions write, as the builder refuses from them.

use super::*;
use crate::registry::Backend;
use crate::registry::CellException;
use crate::registry::DtypeBackendSupport;
use crate::registry::DtypeSupport;
use crate::registry::rerank::entry::RerankEntry;
use crate::registry::rerank::qwen3_reranker::QWEN3_RERANKER_0_6B;
use crate::registry::rerank::qwen3_reranker::QWEN3_RERANKER_4B;

fn cell(rows: &DtypeBackendSupport, dtype: DType, backend: Backend) -> Support {
  rows.row(dtype).get(backend)
}

/// The rows the derivation gives an entry's statuses with `accel_only` as its accelerator-only dtypes, before any
/// exception is written over them.
fn derivation(entry: &RerankEntry, accel_only: &[DType]) -> DtypeBackendSupport {
  let backends = BackendSupport {
    cpu: entry.cpu,
    metal: entry.metal,
    cuda: entry.cuda,
  };
  DtypeBackendSupport::derive(backends, entry.dtypes, accel_only)
}

/// What a run can leave one cell as: not run, refused, or awaiting its run. An exception lowers a cell to one of
/// these and to nothing else: a `Verified` cell comes from the derivation's rules alone, and `NotApplicable` is the
/// shape of an entry with no device axis, never of one cell.
const RUN_STATES: [Support; 3] = [Support::Untested, Support::Unsupported, Support::Pending];

/// Each exception of `entry` names F32, F16 or BF16, gives a reason, is the only one for its cell, writes one of
/// `RUN_STATES` on the processor or Metal, since no run has reached CUDA, changes its cell from what the derivation
/// alone gives, is not a processor refusal that listing its dtype in `accel_only_dtypes` would give, and reaches the
/// descriptor.
fn assert_exceptions_hold(entry: &RerankEntry) {
  let derived = derivation(entry, entry.accel_only_dtypes);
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
      RUN_STATES.contains(&exception.status),
      "{id}: {exception:?} writes a status no run leaves; an exception lowers a cell to untested, unsupported or pending"
    );
    assert_ne!(
      backend,
      Backend::Cuda,
      "{id}: {exception:?} writes a CUDA cell, and no run has reached CUDA"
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
    let mut accel_only = entry.accel_only_dtypes.to_vec();
    accel_only.push(dtype);
    assert_ne!(
      derived.with_exceptions(&[*exception]),
      derivation(entry, &accel_only),
      "{id}: {exception:?} is a processor refusal; list {dtype:?} in accel_only_dtypes instead"
    );
    assert_eq!(
      cell(&described, dtype, backend),
      exception.status,
      "{id}: {exception:?} does not reach the descriptor"
    );
  }
}

/// Every exception of every registered entry holds to `assert_exceptions_hold`'s rules.
#[test]
fn every_cell_exception_takes_effect() {
  for entry in ENTRIES {
    assert_exceptions_hold(entry);
  }
}

/// `registry::tests::verified` counts the `Verified` cells of every descriptor, exceptions included. No exception
/// writes `Verified`, so each cell that guard counts is one the derivation gave from the entry's own statuses, and no
/// exception can carry an entry past it.
#[test]
fn every_verified_cell_is_one_the_derivation_gave() {
  for entry in ENTRIES {
    let derived = derivation(entry, entry.accel_only_dtypes);
    let described = entry.descriptor().dtype_backends;
    for dtype in [DType::F32, DType::F16, DType::BF16] {
      for backend in [Backend::Cpu, Backend::Metal, Backend::Cuda] {
        if cell(&described, dtype, backend) == Support::Verified {
          assert_eq!(
            cell(&derived, dtype, backend),
            Support::Verified,
            "{}: {dtype:?} on {backend:?} is verified by an exception alone",
            entry.id
          );
        }
      }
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

/// The two states the 4B's pending runs can leave, each recorded on the registered entry with one exception that holds
/// to every rule above: the processor's F32 run passes while the Metal F32 load stays refused for memory, or the Metal
/// F32 run crosses its ceiling while the processor's F32 run is still pending. BF16 stays verified on Metal and F16
/// refused everywhere.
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
  assert_exceptions_hold(&cpu_passed);
  let rows = cpu_passed.descriptor().dtype_backends;
  assert_eq!(rows.f32, row(verified, untested, untested));
  assert_eq!((rows.f16, rows.bf16), (registered.f16, registered.bf16));
  let metal_missed = RerankEntry {
    cell_exceptions: &[METAL_F32_MISSED],
    ..QWEN3_RERANKER_4B
  };
  assert_exceptions_hold(&metal_missed);
  let rows = metal_missed.descriptor().dtype_backends;
  assert_eq!(rows.f32, row(pending, unsupported, untested));
  assert_eq!((rows.f16, rows.bf16), (registered.f16, registered.bf16));
}

/// `dtype_needs_accelerator` reads each descriptor's final rows, the ones the builder refuses from: the processor
/// refuses the dtype and Metal does not. F32 needs no accelerator for any entry; F16 needs one for every entry but
/// `Qwen/Qwen3-Reranker-4B`, whose F16 Metal refuses too; BF16 needs one for every entry, since the processor refuses
/// BF16 for all of them.
#[test]
fn dtype_needs_accelerator_reads_the_rows_the_builder_refuses_from() {
  for descriptor in all() {
    let id = descriptor.id.as_str();
    assert!(!dtype_needs_accelerator(id, DType::F32), "{id} f32");
    assert_eq!(
      dtype_needs_accelerator(id, DType::F16),
      id != QWEN3_RERANKER_4B.id,
      "{id} f16"
    );
    assert!(dtype_needs_accelerator(id, DType::BF16), "{id} bf16");
  }
}

/// The answer moves with an exception: `Qwen/Qwen3-Reranker-0.6B`'s F16 is accelerator-only, and a Metal F16 run
/// that missed its ceiling, recorded as one exception, leaves the processor and Metal both refused, so its F16 no
/// longer needs an accelerator: no device this catalog's runs reach computes it.
#[test]
fn an_exception_moves_the_answer_with_its_row() {
  let metal_f16_missed = RerankEntry {
    cell_exceptions: &[CellException {
      dtype: DType::F16,
      backend: Backend::Metal,
      status: Support::Unsupported,
      reason: "a Metal F16 run past the checkpoint's ceiling",
    }],
    ..QWEN3_RERANKER_0_6B
  };
  assert_exceptions_hold(&metal_f16_missed);
  assert!(QWEN3_RERANKER_0_6B.needs_accelerator(DType::F16));
  assert!(!metal_f16_missed.needs_accelerator(DType::F16));
}
