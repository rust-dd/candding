//! Sparse output heads: one `SparseModel` implementation per `SparseHead` variant.

pub mod m3;
pub mod splade;

pub use m3::M3Sparse;
pub use splade::SpladeSparse;
