//! Text processing and index arithmetic for `Qdrant/minicoil-v1`, landed ahead of the head and the registry
//! entry that will use them (see `docs/superpowers/specs/2026-09-17-candding-phase-3c-minicoil-design.md`).
//!
//! Everything in this module is pure: no tensor, no device, no model weight. minicoil resolves whole words
//! against its own private, shipped vocabulary before any arithmetic on hidden states happens, and that
//! resolution — subword rejoining, the vocabulary and its stem alias table, the stopword list, and the two ways
//! a word becomes a sparse index — is what these submodules provide. The head that pools hidden states per word
//! and gathers each word's own projection matrix, and the registry entry that ships it, both come later.

mod stemmer;

pub mod index;
pub mod stopwords;
pub mod vocab;
pub mod words;
