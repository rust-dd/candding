//! The multi-vector catalog: parallel to `registry::sparse`, with its own descriptor, `all`, `lookup` and
//! `by_phase` rather than shared ones — a multi-vector row's shape has no `dim`, `pooling`, `normalize` (as the
//! dense catalog means it) or `vocab_size` to share with either existing registry, so it earns its own rather
//! than approximating one of theirs. Empty today: this part of Phase 4a registers the surface only, and no
//! checkpoint has earned a place here yet the way every dense and sparse entry already has, proved by its own
//! golden run rather than added speculatively — see `tests::the_entry_array_is_still_empty`.

mod entry;

use candle_core::DType;
pub use entry::MultiVectorDescriptor;
use entry::MultiVectorEntry;

const ENTRIES: &[MultiVectorEntry] = &[];

/// Every registered multi-vector entry, in registration order. Empty until a later part of this milestone adds
/// its first one.
pub fn all() -> Vec<MultiVectorDescriptor> {
  ENTRIES.iter().map(MultiVectorEntry::descriptor).collect()
}

fn entry_for(id: &str) -> Option<&'static MultiVectorEntry> {
  ENTRIES
    .iter()
    .find(|entry| entry.id.eq_ignore_ascii_case(id))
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

/// Whether a registered multi-vector id computes `dtype` correctly only on an accelerator, mirroring
/// `registry::dtype_needs_accelerator`/`registry::sparse::dtype_needs_accelerator`. An id outside this registry
/// is assumed fine, exactly as both of those assume.
pub fn dtype_needs_accelerator(id: &str, dtype: DType) -> bool {
  entry_for(id).is_some_and(|entry| entry.accel_only_dtypes.contains(&dtype))
}

#[cfg(test)]
mod tests;
