//! The catalogs beside the dense one, as the builders' refusals name them.

use super::entry_for;
use super::multi_vector;
use super::rerank;
use super::sparse;

/// A catalog beside the dense one: where an id the dense builder refuses is registered, or where a builder looked
/// an unregistered id up. Each names the builder that loads its entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Catalog {
  /// `registry::sparse`, for a head that runs an encoder: `SparseTextEmbedding::builder`.
  Sparse,
  /// `registry::sparse`'s computed entry, `Qdrant/bm25`, which `Bm25TextEmbedding::builder` loads.
  Bm25,
  /// `registry::multi_vector`: `MultiVectorTextEmbedding::builder`.
  MultiVector,
  /// Page images and text queries projected into token vectors.
  MultiVectorImage,
  /// `registry::rerank`: `TextCrossEncoder::builder`.
  Rerank,
}

impl Catalog {
  pub(crate) fn name(self) -> &'static str {
    match self {
      Catalog::Sparse | Catalog::Bm25 => "sparse",
      Catalog::MultiVector | Catalog::MultiVectorImage => "multi-vector",
      Catalog::Rerank => "rerank",
    }
  }

  /// The builder that loads an entry of this catalog, and the command that runs it where the CLI has one.
  pub(crate) fn entry_point(self) -> &'static str {
    match self {
      Catalog::Sparse => "`SparseTextEmbedding::builder` (`candding embed --sparse`)",
      Catalog::Bm25 => "`Bm25TextEmbedding::builder`",
      Catalog::MultiVector => {
        "`MultiVectorTextEmbedding::builder` (`candding embed --multi-vector`)"
      }
      Catalog::MultiVectorImage => {
        "`MultiVectorImageEmbedding::builder` (`candding embed --image --multi-vector`)"
      }
      Catalog::Rerank => "`TextCrossEncoder::builder` (`candding rerank`)",
    }
  }

  /// What no file of an unregistered checkpoint states, so a caller's descriptor has to.
  pub(crate) fn unstated_facts(self) -> &'static str {
    match self {
      Catalog::Sparse | Catalog::Bm25 => "its head or vocabulary",
      Catalog::MultiVector | Catalog::MultiVectorImage => "its head or projection shape",
      Catalog::Rerank => "its head or score activation",
    }
  }
}

/// The catalog that registers `id` when the dense one does not, checked in the order sparse, multi-vector, rerank;
/// `None` for a dense id, which the dense builder serves, and for an id no catalog carries.
pub(crate) fn other_catalog(id: &str) -> Option<Catalog> {
  if entry_for(id).is_some() {
    return None;
  }
  if let Some(descriptor) = sparse::lookup(id) {
    return Some(match descriptor.computation {
      sparse::SparseComputation::Computed => Catalog::Bm25,
      sparse::SparseComputation::Encoded => Catalog::Sparse,
    });
  }
  if let Some(model) = multi_vector::lookup(id) {
    return Some(if model.head == crate::models::MultiVectorHead::ColPali {
      Catalog::MultiVectorImage
    } else {
      Catalog::MultiVector
    });
  }
  rerank::lookup(id).map(|_| Catalog::Rerank)
}
