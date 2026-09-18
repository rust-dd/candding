//! `Qdrant/bm25`'s own entry point on the sparse surface — beside `SparseTextEmbedding`, not behind it.
//!
//! **Why this exists instead of a `SparseTextEmbedding` for `"Qdrant/bm25"`.** `SparseTextEmbeddingBuilder::
//! build` resolves a `Device`, a `DType`, a Hugging Face snapshot and a `VarBuilder`, then calls `models::
//! load_sparse` to build a `Box<dyn SparseModel>` whose one method takes an already-tokenized `&EncoderInput` —
//! four `candle_core::Tensor`s. `Qdrant/bm25` has no encoder, no vocabulary, no device, no numeric format and no
//! weight file: building any of those four things for it would mean constructing a tensor nobody reads, on a
//! device that means nothing to it, in a dtype it never uses. `SparseTextEmbeddingBuilder::build` refuses this id
//! before doing any of that (`registry::sparse::SparseComputation::Computed` is the check), and `models::
//! load_sparse` refuses `SparseHead::Bm25` too, for a caller who reaches it some other way — see both refusals'
//! own doc comments. This module is the real entry point, not a workaround bolted onto the refused one.
//!
//! **The seam, by what it does not have.** `Bm25TextEmbeddingBuilder` has no `.device(..)` and no `.dtype(..)`
//! method: neither exists to omit a default for, so the type itself says a caller cannot ask for either, rather
//! than accepting and silently ignoring one. `.build()` returns `Bm25TextEmbedding` directly, not a `Result`:
//! nothing between a caller's `.build()` call and a usable value touches a filesystem, a network or a device —
//! the one stopword list this type needs is `include_str!`-compiled into the binary — so there is no failure
//! mode a `Result` would ever carry. `embed`/`embed_query` return `Vec<SparseEmbedding>` directly for the same
//! reason, and take no `batch_size`: nothing here builds a shared device tensor for a batch to size, so every
//! text is independent work, not a chunk of one.
//!
//! **Language.** English only, today — see `models::sparse::bm25`'s own module doc and `registry::sparse::BM25`'s
//! own doc comment for what the reference supports and what this port does not. There is deliberately no
//! `.language(..)` builder method that would accept a string and silently do the wrong thing for anything but
//! `"english"`; a future one can be added without breaking a caller who already wrote `Bm25TextEmbedding::
//! builder().build()`, since a new method with a default is not a breaking change to callers who never call it.

use crate::models::sparse::bm25_embed_document;
use crate::models::sparse::bm25_embed_query;
use crate::models::sparse::stopwords::Stopwords;
use crate::registry;
use crate::registry::sparse::SparseDescriptor;
use crate::sparse::SparseEmbedding;

/// The published English stopword list `Qdrant/bm25` ships as `english.txt` (also `stopwords.txt`), compiled in
/// rather than fetched — see `registry::sparse::BM25`'s own doc comment for the byte-identity check against a
/// fresh download and why this port needs no network call at all for its one supported language.
const ENGLISH_STOPWORDS: &str = include_str!("../models/sparse/english_stopwords.txt");

/// A ready-to-use `Qdrant/bm25` embedder: one stopword list, nothing else. `descriptor` is looked up once here
/// rather than reconstructed on every call, the same shape `SparseTextEmbedding` already holds its own
/// `SparseDescriptor` in.
pub struct Bm25TextEmbedding {
  stopwords: Stopwords,
  descriptor: SparseDescriptor,
}

impl Bm25TextEmbedding {
  pub fn builder() -> Bm25TextEmbeddingBuilder {
    Bm25TextEmbeddingBuilder::new()
  }

  pub fn descriptor(&self) -> &SparseDescriptor {
    &self.descriptor
  }

  /// The passage path: `Bm25.raw_embed`'s own term-frequency saturation, one row per text.
  pub fn embed<S: AsRef<str>>(&self, texts: &[S]) -> Vec<SparseEmbedding> {
    texts
      .iter()
      .map(|text| bm25_embed_document(text.as_ref(), &self.stopwords))
      .collect()
  }

  /// The query path: `Bm25.query_embed`'s own uniform weighting, one row per text.
  pub fn embed_query<S: AsRef<str>>(&self, texts: &[S]) -> Vec<SparseEmbedding> {
    texts
      .iter()
      .map(|text| bm25_embed_query(text.as_ref(), &self.stopwords))
      .collect()
  }
}

/// No fields today: nothing about this model is configurable yet (see this module's own doc comment for why
/// language is the one axis a future version might add here). A struct rather than a bare `Bm25TextEmbedding::
/// new()` even so, for the same reason every other embedding surface in this crate is a builder: a caller who
/// already writes `Bm25TextEmbedding::builder().build()` is unaffected the day a real option is added.
pub struct Bm25TextEmbeddingBuilder {
  _private: (),
}

impl Bm25TextEmbeddingBuilder {
  pub(crate) fn new() -> Self {
    Self { _private: () }
  }

  /// Cannot fail: the one resource this type needs is compiled into the binary, and the registry lookup below
  /// names this crate's own literal id, not a caller-supplied one — an `.expect` on an invariant this crate
  /// guarantees about itself, not a claim about anything a caller controls.
  pub fn build(self) -> Bm25TextEmbedding {
    Bm25TextEmbedding {
      stopwords: Stopwords::parse(ENGLISH_STOPWORDS),
      descriptor: registry::sparse::lookup("Qdrant/bm25")
        .expect("Qdrant/bm25 is a registered sparse entry"),
    }
  }
}

#[cfg(test)]
mod tests;
