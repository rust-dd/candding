//! `Qdrant/bm25`'s entry point beside `SparseTextEmbedding`: no encoder, device, dtype or weights, so `build()` and
//! the embed calls return values rather than a `Result` and take no batch size. English only today.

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

  /// The passage side, the same rows as `passage_embed`.
  pub fn embed<S: AsRef<str>>(&self, texts: &[S]) -> Vec<SparseEmbedding> {
    self.passage_embed(texts)
  }

  /// The passage side: `Bm25.raw_embed`'s own term-frequency saturation, one row per text.
  pub fn passage_embed<S: AsRef<str>>(&self, texts: &[S]) -> Vec<SparseEmbedding> {
    texts
      .iter()
      .map(|text| bm25_embed_document(text.as_ref(), &self.stopwords))
      .collect()
  }

  /// The query side: `Bm25.query_embed`'s own uniform weighting, one row per text.
  pub fn query_embed<S: AsRef<str>>(&self, texts: &[S]) -> Vec<SparseEmbedding> {
    texts
      .iter()
      .map(|text| bm25_embed_query(text.as_ref(), &self.stopwords))
      .collect()
  }
}

/// No options today; a builder anyway, so a later one, such as a language, leaves
/// `Bm25TextEmbedding::builder().build()` unchanged.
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
