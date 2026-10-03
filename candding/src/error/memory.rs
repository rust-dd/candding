//! How `CanddingError::InsufficientMemory` prints a byte count.

/// Decimal gigabytes, the catalog's own unit for a model's size.
pub(super) fn gb(bytes: &u64) -> String {
  format!("{:.2} GB", *bytes as f64 / 1e9)
}
