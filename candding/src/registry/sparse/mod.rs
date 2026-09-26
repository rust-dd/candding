//! The sparse catalog: parallel to `registry`'s dense one, with its own descriptor and its own `all`, `lookup`
//! and `by_phase` rather than shared ones, since a sparse row's shape has no `dim`, `pooling` or `normalize` to
//! share. One file per entry, mirroring the dense registry's one-file-per-family split: each entry's own
//! measurement history is long enough on its own that three of them in one file went well past the house
//! 300-line cap.

mod bge_m3;
mod bm25;
mod bm42;
mod entry;
mod minicoil;
mod splade_code;
mod splade_pp;

use bge_m3::BGE_M3_SPARSE;
use bm25::BM25;
use bm42::BM42;
use candle_core::DType;
pub use entry::SparseComputation;
pub use entry::SparseDescriptor;
use entry::SparseEntry;
use minicoil::MINICOIL_V1;
use splade_code::NAVER_SPLADE_CODE_06B;
use splade_pp::SPLADE_PP_EN_V1;

use crate::registry::WeightsFormat;

/// Sparse entries land already proven: each one's golden run is what earns it a place here, the same rule the
/// dense registry follows for every entry it carries — except `BM25`, which has no device or dtype axis for a
/// golden run to sweep at all, and is proven instead by unit tests pinned against a hand-reconstructed run of its
/// own reference pipeline; see `BM25`'s own doc comment for what that run measured. `registry::tests::verified`
/// fails the default suite for an entry that carries no `Verified` cell, `BM25`'s all-`NotApplicable` shape aside.
const ENTRIES: &[SparseEntry] = &[
  SPLADE_PP_EN_V1,
  BGE_M3_SPARSE,
  NAVER_SPLADE_CODE_06B,
  MINICOIL_V1,
  BM42,
  BM25,
];

/// Every registered sparse entry, in registration order.
pub fn all() -> Vec<SparseDescriptor> {
  ENTRIES.iter().map(SparseEntry::descriptor).collect()
}

fn entry_for(id: &str) -> Option<&'static SparseEntry> {
  ENTRIES
    .iter()
    .find(|entry| entry.id.eq_ignore_ascii_case(id))
}

/// This registry's own spelling of an id it carries, for `registry::canonical_id`.
pub(crate) fn canonical_id(id: &str) -> Option<&'static str> {
  entry_for(id).map(|entry| entry.id)
}

/// Case-insensitive lookup by repository id.
pub fn lookup(id: &str) -> Option<SparseDescriptor> {
  entry_for(id).map(SparseEntry::descriptor)
}

/// Whether a registered sparse id computes `dtype` correctly only on an accelerator, the same question
/// `registry::dtype_needs_accelerator` answers for the dense catalog and answered the same way:
/// `BackendSupport::needs_accelerator` over `SparseDescriptor::dtype_backends`, the row the sparse builder refuses
/// from. An id outside the sparse registry has no entry to consult and is assumed fine, exactly as the dense
/// function assumes for an id outside its own registry.
pub fn dtype_needs_accelerator(id: &str, dtype: DType) -> bool {
  entry_for(id).is_some_and(|entry| {
    entry
      .descriptor()
      .dtype_backends
      .row(dtype)
      .needs_accelerator()
  })
}

/// Every registered sparse entry for a phase, in registration order — the signature `registry::by_phase`
/// already has, so a caller that wants one phase from both catalogs (`fetch phase:<n>`, `list-models --phase`)
/// can query them identically instead of special-casing which registry a filter applies to.
pub fn by_phase(phase: u8) -> Vec<SparseDescriptor> {
  ENTRIES
    .iter()
    .filter(|entry| entry.phase == phase)
    .map(SparseEntry::descriptor)
    .collect()
}

/// The weight format a sparse entry's own `head_source` repository should be fetched under, keyed by that
/// second id rather than by the entry's own `id` — `registry::weights_format`'s own fallback chain consults this
/// last, after the dense and sparse registries' direct-id lookups both miss, which is exactly the case for
/// `Qdrant/minicoil-v1`: nothing registers that id directly, so a plain `candding-cli fetch Qdrant/minicoil-v1`
/// would otherwise fall through to the safetensors default and fetch nothing useful at all (that repository
/// publishes no safetensors, only ONNX and the two files this port actually needs). Every `head_source` today
/// needs `WeightsFormat::Npy`, since a head that needed its own extra file in some other format would keep it in
/// the same repository as its encoder the way `BAAI/bge-m3`'s `sparse_linear.pt` already does, so this returns
/// that format unconditionally rather than threading a second format field through `SparseEntry`.
pub fn head_source_format(id: &str) -> Option<WeightsFormat> {
  ENTRIES
    .iter()
    .find(|entry| {
      entry
        .head_source
        .is_some_and(|source| source.eq_ignore_ascii_case(id))
    })
    .map(|_| WeightsFormat::Npy)
}

/// The revision a `head_source` repository is pinned to, keyed by that second id the same way
/// `head_source_format` is: `candding-cli fetch <id>` names a `head_source` id directly (rather than through a
/// `phase:<n>` filter, which already reaches this pin through `SparseDescriptor::head_revision`), and without
/// this lookup that direct fetch would default to `"main"` instead of the commit `resolve_minicoil_side` actually
/// resolves at load time — the same drift `head_revision` exists to close, reachable through a second path a
/// phase filter does not take.
pub fn head_source_revision(id: &str) -> Option<&'static str> {
  ENTRIES
    .iter()
    .find(|entry| {
      entry
        .head_source
        .is_some_and(|source| source.eq_ignore_ascii_case(id))
    })
    .and_then(|entry| entry.head_revision)
}
