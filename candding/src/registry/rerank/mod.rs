//! The rerank catalog: parallel to `registry::multi_vector`/`registry::sparse`, with its own descriptor, `all`,
//! `lookup` and `by_phase` rather than shared ones — a rerank row's shape has no `dim`, `pooling`, `normalize`
//! (as the dense catalog means it), `vocab_size` (as the sparse catalog means it) or `projection_out` (as the
//! multi-vector catalog means it) to share with any existing registry, so it earns its own rather than
//! approximating one of theirs.
//!
//! Empty today: this part of Phase 5a lays the surface only, and no checkpoint has earned a place here yet the
//! way every dense, sparse and multi-vector entry already has, proved by its own golden run rather than added
//! speculatively — see `tests::the_entry_array_is_still_empty`. `cross-encoder/ms-marco-MiniLM-L6-v2`,
//! `jinaai/jina-reranker-v1-tiny-en`, `BAAI/bge-reranker-base` and `BAAI/bge-reranker-v2-m3` are this phase's own
//! four candidates (`docs/superpowers/specs/2026-09-22-candding-phase-5a-design.md`); none is registered by this
//! part.

mod entry;

use candle_core::DType;
pub use entry::RerankDescriptor;
use entry::RerankEntry;

const ENTRIES: &[RerankEntry] = &[];

/// Every registered rerank entry, in registration order. Empty until a later part of this milestone adds its
/// first one.
pub fn all() -> Vec<RerankDescriptor> {
  ENTRIES.iter().map(RerankEntry::descriptor).collect()
}

fn entry_for(id: &str) -> Option<&'static RerankEntry> {
  ENTRIES
    .iter()
    .find(|entry| entry.id.eq_ignore_ascii_case(id))
}

/// Case-insensitive lookup by repository id, mirroring `registry::lookup`/`registry::sparse::lookup`/
/// `registry::multi_vector::lookup`.
pub fn lookup(id: &str) -> Option<RerankDescriptor> {
  entry_for(id).map(RerankEntry::descriptor)
}

/// Every registered rerank entry for a phase, in registration order — the same signature
/// `registry::by_phase`/`registry::sparse::by_phase`/`registry::multi_vector::by_phase` already share.
pub fn by_phase(phase: u8) -> Vec<RerankDescriptor> {
  ENTRIES
    .iter()
    .filter(|entry| entry.phase == phase)
    .map(RerankEntry::descriptor)
    .collect()
}

/// Whether a registered rerank id computes `dtype` correctly only on an accelerator, mirroring
/// `registry::dtype_needs_accelerator`/`registry::sparse::dtype_needs_accelerator`/
/// `registry::multi_vector::dtype_needs_accelerator`. An id outside this registry is assumed fine, exactly as
/// every one of those three assumes.
pub fn dtype_needs_accelerator(id: &str, dtype: DType) -> bool {
  entry_for(id).is_some_and(|entry| entry.accel_only_dtypes.contains(&dtype))
}

#[cfg(test)]
mod tests;
