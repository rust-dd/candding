//! The sparse catalog: parallel to `registry`'s dense one, with its own descriptor and its own `all`/`lookup`
//! rather than a shared one, since a sparse row's shape has no `dim`, `pooling` or `normalize` to share.

mod entry;

pub use entry::SparseDescriptor;
use entry::SparseEntry;

/// Sparse entries land already proven: each one's golden run is what earns it a place here, the same rule the
/// dense registry follows for every entry it carries.
const ENTRIES: &[SparseEntry] = &[];

/// Every registered sparse entry, in registration order.
pub fn all() -> Vec<SparseDescriptor> {
  ENTRIES.iter().map(SparseEntry::descriptor).collect()
}

/// Case-insensitive lookup by repository id.
pub fn lookup(id: &str) -> Option<SparseDescriptor> {
  ENTRIES
    .iter()
    .find(|entry| entry.id.eq_ignore_ascii_case(id))
    .map(SparseEntry::descriptor)
}
