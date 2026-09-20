//! The multi-vector trait and its dispatch, parallel to `SparseModel`/`load_sparse` in the parent module: a
//! third output kind beside `Encoder`'s dense tensor and `SparseModel`'s sparse rows. Split into its own file
//! purely to keep `models/mod.rs` under the house 300-line cap — every item here is re-exported from that
//! module, so `candding::models::MultiVectorModel` and friends are unaffected by which file defines them.
//!
//! `MultiVectorHead::M3Colbert` has a real implementation as of Phase 4a Part 2 (`m3_colbert::M3Colbert`);
//! `StanfordColbert` still refuses, the way both did before this part — see `load_multi_vector`'s own doc.

mod m3_colbert;

use std::path::Path;
use std::path::PathBuf;

use candle_nn::VarBuilder;
use serde::Deserialize;
use serde::Serialize;

use super::EncoderInput;
use crate::error::CanddingError;
use crate::error::Result;
use crate::loader::COLBERT_LINEAR_FILENAME;
use crate::multi_vector::MultiVectorEmbedding;

/// A multi-vector head produces one `MultiVectorEmbedding` per row from the same per-token hidden states
/// `Encoder` produces; like `SparseModel`, its own forward pass includes whatever projection and postprocessing
/// its output needs, so nothing outside it reaches into the pipeline between the forward call and the embedding
/// it returns.
///
/// `forward` and `forward_query` share no default, unlike `SparseModel`'s own pair: every checkpoint this phase
/// covers marks a query differently from a document before encoding (a distinct marker token at minimum;
/// `.superpowers/sdd/phase-4-facts.md` also measures query-only padding to a fixed length and a document-only
/// punctuation skiplist for the two Stanford-ColBERT-style checkpoints), so a shared default would be wrong for
/// every real implementation rather than a convenience only one head needs to override, the way `SparseModel`'s
/// own default is correct for every head but `MiniCoil`.
pub trait MultiVectorModel: Send + Sync {
  fn forward(&self, input: &EncoderInput) -> Result<Vec<MultiVectorEmbedding>>;
  fn forward_query(&self, input: &EncoderInput) -> Result<Vec<MultiVectorEmbedding>>;
  /// The width every row of every `MultiVectorEmbedding` this model returns carries — this head's own projected
  /// width, not the encoder's hidden size underneath it, the multi-vector counterpart of
  /// `SparseModel::vocab_size`.
  fn dim(&self) -> usize;
  fn max_position_embeddings(&self) -> usize;
}

/// Which multi-vector head a checkpoint runs, the multi-vector counterpart of `SparseHead`. `M3Colbert` is
/// `BAAI/bge-m3`'s own `colbert_linear.pt`: a `Linear(1024, 1024)` with bias, applied to every position after
/// the classification row, which it drops. `StanfordColbert` serves both `colbert-ir/colbertv2.0` and
/// `answerdotai/answerai-colbert-small-v1`: the same `architectures: ["HF_ColBERT"]` reference loader, a
/// bias-free root `linear.weight` applied to every position including the classification row, which both
/// keep — the opposite of `M3Colbert`'s own convention, not a variant of it, which is why one shared head
/// parameterized by the registry's own per-checkpoint widths serves both rather than a third variant for the
/// smaller checkpoint (`.superpowers/sdd/phase-4-facts.md` §6: "a single new... head... parameterized by these
/// numbers, not defaults invented by the loader"). `jinaai/jina-colbert-v2` needs neither: its own README claims
/// the ALiBi JinaBERT family candding already ships, and measurement says that claim is false — a fused-QKV,
/// pre-norm, rotary, no-position-table encoder candding has not ported at all — which is exactly why the design
/// document defers it to its own milestone rather than naming a third variant here for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MultiVectorHead {
  M3Colbert,
  StanfordColbert,
}

/// Builds a `Box<dyn MultiVectorModel>` for a head, parallel to `load_sparse`. `config_json`/`vb` are the same
/// pair every other loader in this crate takes; `colbert_linear` is `ModelFiles::colbert_linear`, resolved the
/// same way `load_sparse`'s own `sparse_linear` parameter is, and only `MultiVectorHead::M3Colbert` reads it —
/// `StanfordColbert` still refuses today, since Part 2 of Phase 4a gives a real implementation to the cheapest of
/// the three checkpoints this milestone covers and leaves the other two for Part 3, the same way this crate's
/// families are ported one at a time rather than all at once. The match stays exhaustive over `MultiVectorHead`,
/// so a third variant added later fails to compile here until this function says what it does with it, rather
/// than silently reaching this arm at runtime for a head that should already work.
pub fn load_multi_vector(
  head: MultiVectorHead,
  config_json: &str,
  vb: VarBuilder,
  colbert_linear: Option<&Path>,
) -> Result<Box<dyn MultiVectorModel>> {
  match head {
    MultiVectorHead::M3Colbert => {
      let colbert_linear = colbert_linear
        .ok_or_else(|| CanddingError::MissingFile(PathBuf::from(COLBERT_LINEAR_FILENAME)))?;
      Ok(Box::new(m3_colbert::M3Colbert::load(
        serde_json::from_str(config_json)?,
        vb,
        colbert_linear,
      )?))
    }
    MultiVectorHead::StanfordColbert => Err(CanddingError::MultiVectorHeadUnimplemented(
      "stanford_colbert".to_string(),
    )),
  }
}

#[cfg(test)]
mod tests;
