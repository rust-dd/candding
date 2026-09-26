//! The multi-vector catalog: parallel to `registry::sparse`, with its own descriptor, `all`, `lookup` and
//! `by_phase` rather than shared ones — a multi-vector row's shape has no `dim`, `pooling`, `normalize` (as the
//! dense catalog means it) or `vocab_size` to share with either existing registry, so it earns its own rather
//! than approximating one of theirs. `BAAI/bge-m3` is the first entry (Phase 4a Part 2); `colbert-ir/colbertv2.0`
//! and `answerdotai/answerai-colbert-small-v1` follow in Part 3, sharing `MultiVectorHead::StanfordColbert` — one
//! reference loader, two projection shapes. `jinaai/jina-colbert-v2` follows in Phase 4b Part 2, closing Phase 4:
//! its own encoder family (`registry::Family::XlmRobertaFlash`), its own head (`MultiVectorHead::JinaColbert`)
//! and a fourth per-checkpoint convention, `attends_to_mask_tokens`, beside `keeps_cls_row` and `score_reduction`.

mod answerai_colbert_small;
mod bge_m3;
mod colbertv2;
mod entry;
mod jina_colbert_v2;

use answerai_colbert_small::ANSWERAI_COLBERT_SMALL_MULTI_VECTOR;
use bge_m3::BGE_M3_MULTI_VECTOR;
use candle_core::DType;
use colbertv2::COLBERTV2_MULTI_VECTOR;
pub use entry::MultiVectorDescriptor;
use entry::MultiVectorEntry;
use jina_colbert_v2::JINA_COLBERT_V2_MULTI_VECTOR;

/// Entries land already proven, the same rule the dense and sparse registries both follow: each one's golden run
/// is what earns it a place here, and `registry::tests::verified` fails the default suite for an entry that
/// carries no `Verified` cell.
const ENTRIES: &[MultiVectorEntry] = &[
  BGE_M3_MULTI_VECTOR,
  COLBERTV2_MULTI_VECTOR,
  ANSWERAI_COLBERT_SMALL_MULTI_VECTOR,
  JINA_COLBERT_V2_MULTI_VECTOR,
];

/// Every registered multi-vector entry, in registration order.
pub fn all() -> Vec<MultiVectorDescriptor> {
  ENTRIES.iter().map(MultiVectorEntry::descriptor).collect()
}

fn entry_for(id: &str) -> Option<&'static MultiVectorEntry> {
  ENTRIES
    .iter()
    .find(|entry| entry.id.eq_ignore_ascii_case(id))
}

/// This registry's own spelling of an id it carries, for `registry::canonical_id`.
pub(crate) fn canonical_id(id: &str) -> Option<&'static str> {
  entry_for(id).map(|entry| entry.id)
}

/// Case-insensitive lookup by repository id, mirroring `registry::lookup`/`registry::sparse::lookup`.
pub fn lookup(id: &str) -> Option<MultiVectorDescriptor> {
  entry_for(id).map(MultiVectorEntry::descriptor)
}

/// Every registered multi-vector entry for a phase, in registration order — the same signature
/// `registry::by_phase`/`registry::sparse::by_phase` already share.
pub fn by_phase(phase: u8) -> Vec<MultiVectorDescriptor> {
  ENTRIES
    .iter()
    .filter(|entry| entry.phase == phase)
    .map(MultiVectorEntry::descriptor)
    .collect()
}

/// Whether a registered multi-vector id computes `dtype` correctly only on an accelerator, answered the way
/// `registry::dtype_needs_accelerator`/`registry::sparse::dtype_needs_accelerator` answer it:
/// `BackendSupport::needs_accelerator` over `MultiVectorDescriptor::dtype_backends`, the row the builder refuses
/// from. An id outside this registry is assumed fine, exactly as both of those assume.
pub fn dtype_needs_accelerator(id: &str, dtype: DType) -> bool {
  entry_for(id).is_some_and(|entry| {
    entry
      .descriptor()
      .dtype_backends
      .row(dtype)
      .needs_accelerator()
  })
}

#[cfg(test)]
mod tests;
