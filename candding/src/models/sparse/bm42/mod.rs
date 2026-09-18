//! `Qdrant/all_miniLM_L6_v2_with_attentions`'s sparse head, shipped as `registry::sparse::BM42`,
//! `SparseHead::Bm42`, on `sentence-transformers/all-MiniLM-L6-v2` — the same repository id this catalog already
//! runs as a verified dense `Family::Bert` entry, not a second one: nothing this head needs lives anywhere but
//! that encoder's own checkpoint and config, so there is no second repository to resolve, unlike `minicoil`'s
//! own `head_source`. fastembed calls this model BM42 (`fastembed/sparse/bm42.py`), a name this crate uses only
//! in prose, never as a claim about which project candding follows.
//!
//! Each whole word's score is the last BERT layer's own CLS-to-every-token attention row, averaged over heads
//! and masked, summed over the word's own sub-token span, then reduced across the document by keeping the
//! maximum score among words sharing a stem, and rescored as `ln(1 + value) ^ 0.5` before being hashed with
//! `super::hash::bm25_hash` — the same plain hash `Qdrant/bm25` publishes, over the same reconstructed words
//! `super::words::reconstruct` already gives `minicoil`. What differs from `minicoil` is the filter a
//! reconstructed word passes through before it is scored at all: `pooling`'s own doc comment measures it against
//! `minicoil`'s and states, with evidence, that the two are not the same.
//!
//! `head` is the only public surface; `pooling` is where every word survives, is dropped, or is scored.

mod pooling;

pub mod head;

pub use head::Bm42Sparse;
