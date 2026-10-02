//! The multi-vector trait and its dispatch, parallel to `SparseModel`/`load_sparse` in the parent module: a
//! third output kind beside `Encoder`'s dense tensor and `SparseModel`'s sparse rows. Split into its own file
//! purely to keep `models/mod.rs` under the house 300-line cap — every item here is re-exported from that
//! module, so `candding::models::MultiVectorModel` and friends are unaffected by which file defines them.
//!
//! `MultiVectorHead::M3Colbert` has a real implementation as of Phase 4a Part 2 (`m3_colbert::M3Colbert`);
//! `MultiVectorHead::StanfordColbert` gains one in Part 3 (`stanford_colbert::StanfordColbert`), serving both
//! `colbert-ir/colbertv2.0` and `answerdotai/answerai-colbert-small-v1`; `MultiVectorHead::JinaColbert` gains one
//! in Phase 4b Part 2 (`jina_colbert::JinaColbert`), serving `jinaai/jina-colbert-v2` over the `xlm_roberta_flash`
//! encoder family Part 1 lands first — see `load_multi_vector`'s own doc.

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

/// L2-normalizes every row of a tensor whose last dimension is the row width, at whatever rank it is called with
/// — `(batch, seq, dim)` for both heads in this module. Shared here rather than duplicated in `m3_colbert` and
/// `stanford_colbert`, the one piece of their otherwise-different projection logic that is genuinely identical:
/// both heads read the fact that every row is unit length from their own checkpoint's measured numbers
/// (`.superpowers/sdd/phase-4-facts.md` §5.2's live run for the former, §1.2/§2.2 for the latter), not from a
/// milestone-wide assumption either could silently drop. The epsilon clamp (1e-12) mirrors
/// `embed::postprocess::normalize`'s own, for the same reason — avoiding a division by zero on a degenerate
/// all-zero row without inventing a second convention for it. Not reused from that function directly: `embed`
/// builds on `models`, not the reverse, so a `models`-layer head cannot reach into it, and a multi-vector head
/// normalizes many rows per input rather than one pooled vector.
pub(super) fn l2_normalize_rows(xs: &Tensor) -> Result<Tensor> {
  let last = xs.rank() - 1;
  let norms = xs.sqr()?.sum_keepdim(last)?.sqrt()?.maximum(1e-12)?;
  Ok(xs.broadcast_div(&norms)?)
}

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
  /// `Encoder::weights_dtype` of the encoder the head runs on.
  fn weights_dtype(&self) -> DType;
}

/// Which multi-vector head a checkpoint runs, the multi-vector counterpart of `SparseHead`. `M3Colbert` is
/// `BAAI/bge-m3`'s own `colbert_linear.pt`: a `Linear(1024, 1024)` with bias, applied to every position after
/// the classification row, which it drops. `StanfordColbert` serves both `colbert-ir/colbertv2.0` and
/// `answerdotai/answerai-colbert-small-v1`: the same `architectures: ["HF_ColBERT"]` reference loader, a
/// bias-free root `linear.weight` applied to every position including the classification row, which both
/// keep — the opposite of `M3Colbert`'s own convention, not a variant of it, which is why one shared head
/// parameterized by the registry's own per-checkpoint widths serves both rather than a third variant for the
/// smaller checkpoint (`.superpowers/sdd/phase-4-facts.md` §6: "a single new... head... parameterized by these
/// numbers, not defaults invented by the loader"). `jinaai/jina-colbert-v2` runs a third, `JinaColbert`: the same
/// shape of head as `StanfordColbert`, a bias-free projection applied to every position, but over `models::
/// xlm_roberta_flash::XlmRobertaFlashModel` rather than `models::bert::BertModel` — a fused-QKV, rotary,
/// post-norm encoder `StanfordColbert`'s own concretely-typed `encoder` field cannot hold — and with a fourth
/// per-checkpoint convention neither sibling carries: it attends to its own `[MASK]`-expansion query-padding
/// positions, where both `StanfordColbert` checkpoints do not
/// (`MultiVectorConventions::attends_to_mask_tokens`). Its own README calls it a ColBERT-style model built on the
/// ALiBi JinaBERT family candding already ships; measurement says that is false, which is why it needs its own
/// encoder family (`registry::Family::XlmRobertaFlash`) and its own head rather than reusing either one above.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum MultiVectorHead {
  M3Colbert,
  StanfordColbert,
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
  /// Whether this checkpoint's own encoder self-attention can see the `[MASK]`-expansion positions a padded
  /// query carries past its real content — `true` for `jinaai/jina-colbert-v2`, `false` for both
  /// `StanfordColbert` checkpoints (`.superpowers/sdd/phase-4-facts.md` §1.2 vs §3.2: `attend_to_mask_tokens`,
  /// measured in each checkpoint's own training metadata, not a convention `MultiVectorHead` implies). Read only
  /// by `jina_colbert::JinaColbert::forward_query`, the one head whose own checkpoint sets it `true` today;
  /// `stanford_colbert::StanfordColbert` never reads this field at all, since both checkpoints it serves already
  /// get the `false` behaviour for free from the padding mask `EncoderInput::attention_mask` already carries —
  /// see that head's own `select_query_rows` doc for why. Carried here rather than hardcoded per head so a test
  /// can fail when the flag is flipped, the same discipline `keeps_cls_row`/`normalize`/`projection_bias` already
  /// follow after `.superpowers/sdd/phase-4a-review.md`'s own finding (I1) that a field can be deserialized and
  /// never read.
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
