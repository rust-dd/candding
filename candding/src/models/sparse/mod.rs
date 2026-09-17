//! Sparse output heads: one `SparseModel` implementation per `SparseHead` variant.

pub mod m3;
pub mod minicoil;
pub mod splade;
pub mod splade_tied;

pub use m3::M3Sparse;
pub use minicoil::MiniCoilSparse;
pub use splade::SpladeSparse;
pub use splade_tied::SpladeTiedSparse;
