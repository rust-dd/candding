//! `RerankEntry::cell_exceptions` on `Qwen/Qwen3-Reranker-4B`: both states its pending runs can leave reach the
//! descriptor under `support::rules`, and `dtype_needs_accelerator` answers from the rows exceptions write.

use super::*;
use crate::registry::Backend;
use crate::registry::CellException;
use crate::registry::DtypeSupport;
use crate::registry::rerank::entry::RerankEntry;
use crate::registry::rerank::qwen3_reranker::QWEN3_RERANKER_0_6B;
use crate::registry::rerank::qwen3_reranker::QWEN3_RERANKER_4B;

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
/// to every rule: the processor's F32 run passes while the Metal F32 load stays refused for memory, or the Metal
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
  assert_eq!(cpu_passed.cells().exception_violation(), None);
  let rows = cpu_passed.descriptor().dtype_backends;
  assert_eq!(rows.f32, row(verified, untested, untested));
  assert_eq!((rows.f16, rows.bf16), (registered.f16, registered.bf16));
  let metal_missed = RerankEntry {
    cell_exceptions: &[METAL_F32_MISSED],
    ..QWEN3_RERANKER_4B
  };
  assert_eq!(metal_missed.cells().exception_violation(), None);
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
  assert_eq!(metal_f16_missed.cells().exception_violation(), None);
  assert!(QWEN3_RERANKER_0_6B.needs_accelerator(DType::F16));
  assert!(!metal_f16_missed.needs_accelerator(DType::F16));
}
