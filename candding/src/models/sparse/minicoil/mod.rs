//! `Qdrant/minicoil-v1`'s text processing, index arithmetic and sparse head
//! (see `docs/superpowers/specs/2026-09-17-candding-phase-3c-minicoil-design.md`), shipped as
//! `registry::sparse::MINICOIL_V1`, `SparseHead::MiniCoil`, on the already-verified `jinaai/jina-embeddings-v2-small-en`
//! encoder.
//!
//! `index` and `vocab` are pure: no tensor, no device, no model weight. minicoil resolves whole words against
//! its own private, shipped vocabulary before any arithmetic on hidden states happens, and that resolution — the
//! vocabulary and its stem alias table, and the two ways a word becomes a sparse index — is what these two
//! submodules provide. Word rejoining, stemming and the stopword list itself moved up to `super::words`,
//! `super::stemmer` and `super::stopwords` once `super::bm42` needed the identical three rather than a second
//! copy of each; see those modules' own doc comments for why. `head` is where hidden states, the per-word matrix
//! and a candle device enter: it pools hidden states per word and gathers each word's own projection matrix,
//! built on top of `index` and `vocab` rather than beside them.

mod pooling;

pub mod head;
pub mod index;
pub mod term_frequency;
pub mod vocab;

pub use head::MiniCoilSparse;
