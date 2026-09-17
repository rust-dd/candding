//! `Qdrant/minicoil-v1`'s text processing, index arithmetic and sparse head
//! (see `docs/superpowers/specs/2026-09-17-candding-phase-3c-minicoil-design.md`), shipped as
//! `registry::sparse::MINICOIL_V1`, `SparseHead::MiniCoil`, on the already-verified `jinaai/jina-embeddings-v2-small-en`
//! encoder.
//!
//! `index`, `vocab`, `words` and `stopwords` are pure: no tensor, no device, no model weight. minicoil resolves
//! whole words against its own private, shipped vocabulary before any arithmetic on hidden states happens, and
//! that resolution — subword rejoining, the vocabulary and its stem alias table, the stopword list, and the two
//! ways a word becomes a sparse index — is what these submodules provide. `head` is where hidden states, the
//! per-word matrix and a candle device enter: it pools hidden states per word and gathers each word's own
//! projection matrix, built on top of these five rather than beside them.

mod pooling;
mod stemmer;

pub mod head;
pub mod index;
pub mod stopwords;
pub mod term_frequency;
pub mod vocab;
pub mod words;

pub use head::MiniCoilSparse;
