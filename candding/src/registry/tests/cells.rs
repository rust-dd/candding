//! Every catalog's `CellException`s against `support::rules`, and the rows those exceptions may leave each builder.

use super::*;
use crate::registry::CellException;
use crate::registry::multi_vector;
use crate::registry::rerank;
use crate::registry::sparse;
use crate::registry::support::rules::Cells;

const V: Support = Support::Verified;

/// Every registered entry of the dense, sparse, multi-vector and rerank catalogs, by catalog, as the rules read it.
pub(super) fn every_entry() -> Vec<(&'static str, Cells<'static>)> {
  let mut every: Vec<_> = entries().map(|entry| ("dense", entry.cells())).collect();
  every.extend(
    sparse::ENTRIES
      .iter()
      .map(|entry| ("sparse", entry.cells())),
  );
  every.extend(
    multi_vector::ENTRIES
      .iter()
      .map(|entry| ("multi-vector", entry.cells())),
  );
  every.extend(
    rerank::ENTRIES
      .iter()
      .map(|entry| ("rerank", entry.cells())),
  );
  every
}

#[test]
fn every_cell_exception_in_every_catalog_holds() {
  let every = every_entry();
  assert_eq!(every.len(), 35 + 6 + 4 + 8);
  for (_, cells) in every {
    assert_eq!(cells.exception_violation(), None);
  }
}

/// `registry::tests::verified` counts `Verified` cells, so none may come from an exception.
#[test]
fn no_cell_exception_in_any_catalog_writes_a_verified_cell() {
  for (catalog, cells) in every_entry() {
    let found = cells.verified_by_an_exception();
    assert!(found.is_empty(), "{catalog} {}: {found:?}", cells.id);
  }
}

/// An entry verified on every device and in every dtype, carrying `exceptions`, as a run could leave one.
fn crafted(exceptions: &[CellException]) -> Cells<'_> {
  let backends = BackendSupport {
    cpu: V,
    metal: V,
    cuda: V,
  };
  let rows = DtypeBackendSupport::derive(backends, DtypeSupport::verified(), &[]);
  Cells {
    id: "crafted",
    backends,
    dtypes: DtypeSupport::verified(),
    accel_only: &[],
    exceptions,
    rows: rows.with_exceptions(exceptions),
  }
}

fn exception(dtype: DType, backend: Backend, status: Support) -> CellException {
  CellException {
    dtype,
    backend,
    status,
    reason: "a run that decided this cell",
  }
}

/// A CUDA cell takes `Untested` alone, where the processor and Metal also take a refusal or a pending run.
#[test]
fn a_cuda_exception_writes_untested_and_nothing_else() {
  for status in [Support::Untested, Support::Unsupported, Support::Pending] {
    let on_cuda = [exception(DType::BF16, Backend::Cuda, status)];
    let violation = crafted(&on_cuda).exception_violation();
    if status == Support::Untested {
      assert_eq!(violation, None);
    } else {
      assert!(
        violation.is_some_and(|v| v.contains("a CUDA cell other than untested")),
        "{status:?}"
      );
    }
    let on_metal = [exception(DType::F32, Backend::Metal, status)];
    assert_eq!(crafted(&on_metal).exception_violation(), None, "{status:?}");
  }
}

/// A Metal F32 load that did not fit the machine, which every catalog's descriptor writes over its derived rows.
const METAL_F32_UNRUN: &[CellException] = &[CellException {
  dtype: DType::F32,
  backend: Backend::Metal,
  status: Support::Untested,
  reason: "a Metal F32 load that did not fit the machine",
}];

/// Rerank's own tests run its 4B through the same check.
#[test]
fn the_dense_sparse_and_multi_vector_descriptors_write_their_exceptions() {
  let dense = Entry {
    cell_exceptions: METAL_F32_UNRUN,
    ..crate::registry::bert::ENTRIES[0]
  };
  let sparse = sparse::SparseEntry {
    cell_exceptions: METAL_F32_UNRUN,
    ..sparse::ENTRIES[0]
  };
  let multi_vector = multi_vector::MultiVectorEntry {
    cell_exceptions: METAL_F32_UNRUN,
    ..multi_vector::ENTRIES[0]
  };
  for cells in [dense.cells(), sparse.cells(), multi_vector.cells()] {
    assert_eq!(cells.rows.f32.metal, Support::Untested, "{}", cells.id);
    assert_eq!(cells.exception_violation(), None);
  }
}

/// The dense, sparse and multi-vector builders refuse a dtype everywhere when its Metal cell is `Unsupported` and
/// never on CUDA alone, so on their rows a Metal or CUDA refusal holds on every device; rerank reads each cell.
#[test]
fn a_metal_or_cuda_refusal_holds_everywhere_where_the_builder_reads_metal_for_it() {
  let rows = all()
    .into_iter()
    .map(|d| (d.id, d.dtype_backends))
    .chain(sparse::all().into_iter().map(|d| (d.id, d.dtype_backends)))
    .chain(
      multi_vector::all()
        .into_iter()
        .map(|d| (d.id, d.dtype_backends)),
    );
  for (id, rows) in rows {
    for row in [rows.f32, rows.f16, rows.bf16] {
      let refused = |support: Support| support == Support::Unsupported;
      let everywhere = refused(row.cpu) && refused(row.metal) && refused(row.cuda);
      assert_eq!(refused(row.metal), everywhere, "{id}: {row:?}");
      assert_eq!(refused(row.cuda), everywhere, "{id}: {row:?}");
    }
  }
}
