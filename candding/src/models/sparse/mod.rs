//! Sparse output heads: one `SparseModel` implementation per `SparseHead` variant, plus `bm25`, which implements
//! no such trait at all — see its own module doc for why.
//!
//! `words`, `stemmer`, `stopwords`, `hash` and `punctuation` are text-processing machinery shared by more than
//! one head — WordPiece reconstruction, a Snowball English stemmer, a newline-delimited stopword list, the plain
//! `abs(murmur3_32(stem))` hash `Qdrant/bm25` publishes, and the Unicode general-category punctuation check
//! `fastembed.common.utils.get_all_punctuation()` builds. They started as `minicoil`'s own private submodules and
//! moved up here once a second head needed each one rather than a second copy of it; see each module's own doc
//! comment for the reference citations behind it.

mod bm25;
mod hash;
pub mod m3;
pub mod minicoil;
pub(crate) mod punctuation;
pub mod splade;
pub mod splade_tied;
pub(crate) mod stemmer;
pub mod stopwords;
pub mod words;

pub mod bm42;

pub(crate) use bm25::embed_document as bm25_embed_document;
pub(crate) use bm25::embed_query as bm25_embed_query;
pub use bm42::Bm42Sparse;
pub use m3::M3Sparse;
pub use minicoil::MiniCoilSparse;
pub use splade::SpladeSparse;
pub use splade_tied::SpladeTiedSparse;
