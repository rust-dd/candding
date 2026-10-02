//! The multi-vector trait and its dispatch, a third output kind beside `Encoder`'s dense tensor and `SparseModel`'s
//! rows; `load_multi_vector` builds the head a `MultiVectorHead` names.

mod jina_colbert;
mod m3_colbert;
mod stanford_colbert;

use std::path::Path;
use std::path::PathBuf;

use candle_core::DType;
use candle_core::Tensor;
use candle_nn::VarBuilder;
use serde::Deserialize;
use serde::Serialize;

use super::EncoderInput;
use crate::error::CanddingError;
use crate::error::Result;
use crate::loader::COLBERT_LINEAR_FILENAME;
use crate::multi_vector::MultiVectorEmbedding;

/// L2-normalizes every row of a tensor whose last dimension is the row width, clamping the norm at `1e-12` as
/// `embed::postprocess::normalize` does; `models` cannot depend on `embed`, so that function is not reused.
pub(super) fn l2_normalize_rows(xs: &Tensor) -> Result<Tensor> {
  let last = xs.rank() - 1;
  let norms = xs.sqr()?.sum_keepdim(last)?.sqrt()?.maximum(1e-12)?;
  Ok(xs.broadcast_div(&norms)?)
}

/// A multi-vector head: one `MultiVectorEmbedding` per row, projection and normalization included. `forward` and
/// `forward_query` share no default, since every checkpoint marks or pads a query differently from a document.
pub trait MultiVectorModel: Send + Sync {
  fn forward(&self, input: &EncoderInput) -> Result<Vec<MultiVectorEmbedding>>;
  fn forward_query(&self, input: &EncoderInput) -> Result<Vec<MultiVectorEmbedding>>;
  /// The width every row of every `MultiVectorEmbedding` this model returns carries — this head's own projected
  /// width, not the encoder's hidden size underneath it, the multi-vector counterpart of
  /// `SparseModel::vocab_size`.
  fn dim(&self) -> usize;
  fn max_position_embeddings(&self) -> usize;
  /// `Encoder::weights_dtype` of the encoder the head runs on.
  fn weights_dtype(&self) -> DType;
}

/// Which multi-vector head a checkpoint runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum MultiVectorHead {
  /// A biased `Linear(1024, 1024)` that drops the classification row: `BAAI/bge-m3`.
  M3Colbert,
  /// A bias-free projection that keeps the classification row: `colbert-ir/colbertv2.0` and
  /// `answerdotai/answerai-colbert-small-v1`.
  StanfordColbert,
  /// The same projection over the flash XLM-RoBERTa encoder, the query attending to its mask-token padding:
  /// `jinaai/jina-colbert-v2`.
  JinaColbert,
}

/// The per-checkpoint facts `load_multi_vector` reads and both heads used to hardcode instead: whether the
/// classification row survives (`keeps_cls_row`), the encoder hidden size the projection reads
/// (`projection_in`), the row width it projects to (`projection_out`), whether its `Linear` carries a bias
/// (`projection_bias`) and whether every row is L2-normalized after it (`normalize`). Bundled into one struct
/// rather than five more scalar parameters on `load_multi_vector` and each head's own `load`, which would push
/// both past clippy's own argument-count limit; `models` cannot depend on `registry::multi_vector::
/// MultiVectorEntry` itself (the dependency runs the other way — `registry::multi_vector::entry` already imports
/// `MultiVectorHead` from this module), so this is `models`'s own minimal copy of the fields it actually reads,
/// not a re-export of the registry's descriptor type.
#[derive(Clone, Copy, Debug)]
pub struct MultiVectorConventions {
  pub keeps_cls_row: bool,
  pub projection_in: usize,
  pub projection_out: usize,
  pub projection_bias: bool,
  pub normalize: bool,
  /// Whether the encoder's self-attention sees a query's mask-token padding: `true` for `jinaai/jina-colbert-v2`, read
  /// only by `JinaColbert::forward_query`, and carried here so a test fails when the flag is ignored.
  pub attends_to_mask_tokens: bool,
  /// `registry::multi_vector::MultiVectorEntry::position_scheme`: how a `Family::XlmRobertaFlash` checkpoint numbers
  /// its tokens, `Some(Rotary)` for `jinaai/jina-colbert-v2` and `None` for every other family. Read only by
  /// `jina_colbert::JinaColbert::load`, which hands it to `XlmRobertaFlashModel::load`; that load refuses a checkpoint
  /// whose `config.json` names another scheme, or none.
  pub position_scheme: Option<super::xlm_roberta_flash::PositionScheme>,
}

/// Builds a `Box<dyn MultiVectorModel>` for a head, parallel to `load_sparse`. `config_json`/`vb` are the same
/// pair every other loader in this crate takes; `colbert_linear` is `ModelFiles::colbert_linear`, resolved the
/// same way `load_sparse`'s own `sparse_linear` parameter is, and only `MultiVectorHead::M3Colbert` reads it.
/// `tokenizer_path` is `ModelFiles::tokenizer`, threaded through unconditionally the same way `load_sparse`
/// already threads it for `SparseHead::MiniCoil`/`Bm42`; only `MultiVectorHead::StanfordColbert` reads it, to
/// resolve its own document-side punctuation skiplist once at load time rather than per call. `conventions`
/// carries the registry's own per-checkpoint shape and behaviour; `M3Colbert` ignores `projection_out`, since it
/// derives the identical fact from `colbert_linear.pt`'s own tensor shape instead, but `StanfordColbert` has no
/// second file to read a shape from — its projection lives at the root of the same safetensors its encoder
/// already reads — so this is the one number its `VarBuilder::get` call needs told rather than inferred. The
/// match stays exhaustive over `MultiVectorHead`, so a third variant added later fails to compile here until
/// this function says what it does with it, rather than silently reaching this arm at runtime for a head that
/// should already work.
pub fn load_multi_vector(
  head: MultiVectorHead,
  config_json: &str,
  vb: VarBuilder,
  colbert_linear: Option<&Path>,
  tokenizer_path: &Path,
  conventions: MultiVectorConventions,
) -> Result<Box<dyn MultiVectorModel>> {
  match head {
    MultiVectorHead::M3Colbert => {
      let colbert_linear = colbert_linear
        .ok_or_else(|| CanddingError::MissingFile(PathBuf::from(COLBERT_LINEAR_FILENAME)))?;
      Ok(Box::new(m3_colbert::M3Colbert::load(
        serde_json::from_str(config_json)?,
        vb,
        colbert_linear,
        conventions,
      )?))
    }
    MultiVectorHead::StanfordColbert => {
      let punctuation_ids = crate::tokenizer::ascii_punctuation_ids(tokenizer_path)?;
      Ok(Box::new(stanford_colbert::StanfordColbert::load(
        serde_json::from_str(config_json)?,
        vb,
        punctuation_ids,
        conventions,
      )?))
    }
    MultiVectorHead::JinaColbert => {
      let punctuation_ids = crate::tokenizer::ascii_punctuation_ids(tokenizer_path)?;
      Ok(Box::new(jina_colbert::JinaColbert::load(
        serde_json::from_str(config_json)?,
        vb,
        punctuation_ids,
        conventions,
      )?))
    }
  }
}

#[cfg(test)]
mod tests;
