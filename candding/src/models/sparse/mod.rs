//! Sparse output heads: one `SparseModel` implementation per `SparseHead` variant.
//!
//! `words`, `stemmer`, `stopwords` and `hash` are text-processing machinery shared by more than one head —
//! WordPiece reconstruction, a Snowball English stemmer, a newline-delimited stopword list and the plain
//! `abs(murmur3_32(stem))` hash `Qdrant/bm25` publishes. They started as `minicoil`'s own private submodules and
//! moved up here once a second head needed the identical four rather than a second copy of each; see each
//! module's own doc comment for the reference citations behind it.

mod hash;
pub mod m3;
pub mod minicoil;
pub mod splade;
pub mod splade_tied;
pub(crate) mod stemmer;
pub mod stopwords;
pub mod words;

pub mod bm42;

pub use bm42::Bm42Sparse;
pub use m3::M3Sparse;
pub use minicoil::MiniCoilSparse;
pub use splade::SpladeSparse;
pub use splade_tied::SpladeTiedSparse;
