//! `Qdrant/minicoil-v1` on the jina-embeddings-v2-small-en encoder: `index` and `vocab` are word-to-index
//! logic, `head` brings in hidden states, the per-word matrix and the device.

mod pooling;

pub mod head;
pub mod index;
pub mod term_frequency;
pub mod vocab;

pub use head::MiniCoilSparse;
