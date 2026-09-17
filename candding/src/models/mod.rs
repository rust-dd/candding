//! Model families implementing the `Encoder` trait.

pub mod bert;
pub mod gemma3;
pub mod gte_new;
pub mod jina_bert;
pub mod modernbert;
pub mod mpnet;
pub mod nomic_bert;
pub mod qwen3;
pub mod sparse;
pub mod xlm_roberta;

use std::path::Path;
use std::path::PathBuf;

use candle_core::Tensor;
use candle_nn::VarBuilder;
use serde::Deserialize;
use serde::Serialize;

use crate::error::CanddingError;
use crate::error::Result;
use crate::loader::SPARSE_LINEAR_FILENAME;
use crate::sparse::SparseEmbedding;

/// One padded batch; every tensor is `(batch, seq)` in `u32`. `lengths` holds one real-token count per row of
/// `input_ids`, which right padding makes the index of the last real token plus one; the mask builders assert it.
pub struct EncoderInput<'a> {
  pub input_ids: &'a Tensor,
  pub attention_mask: &'a Tensor,
  pub token_type_ids: &'a Tensor,
  pub lengths: &'a [usize],
}

/// A family produces per-token hidden states; pooling happens outside.
pub trait Encoder: Send + Sync {
  fn forward(&self, input: &EncoderInput) -> Result<Tensor>;
  fn hidden_size(&self) -> usize;
  fn max_position_embeddings(&self) -> usize;
}

pub fn load_encoder(
  model_type: &str,
  config_json: &str,
  vb: VarBuilder,
) -> Result<Box<dyn Encoder>> {
  match model_type {
    "bert" => Ok(Box::new(bert::BertModel::load(
      serde_json::from_str(config_json)?,
      vb,
    )?)),
    "qwen3" => Ok(Box::new(qwen3::Qwen3Model::load(
      serde_json::from_str(config_json)?,
      vb,
    )?)),
    "gemma3_text" => Ok(Box::new(gemma3::Gemma3Model::load(
      serde_json::from_str(config_json)?,
      vb,
    )?)),
    "jina_bert" => Ok(Box::new(jina_bert::JinaBertModel::load(
      serde_json::from_str(config_json)?,
      vb,
    )?)),
    "modernbert" => Ok(Box::new(modernbert::ModernBertModel::load(
      serde_json::from_str(config_json)?,
      vb,
    )?)),
    "mpnet" => Ok(Box::new(mpnet::MPNetModel::load(
      serde_json::from_str(config_json)?,
      vb,
    )?)),
    "new" => Ok(Box::new(gte_new::GteNewModel::load(
      serde_json::from_str(config_json)?,
      vb,
    )?)),
    "nomic_bert" => Ok(Box::new(nomic_bert::NomicBertModel::load(
      serde_json::from_str(config_json)?,
      vb,
    )?)),
    "xlm-roberta" => Ok(Box::new(xlm_roberta::XlmRobertaModel::load(
      serde_json::from_str(config_json)?,
      vb,
    )?)),
    other => Err(CanddingError::UnsupportedArchitecture(other.to_string())),
  }
}

/// A sparse head produces one `SparseEmbedding` per row from the same per-token hidden states `Encoder` produces;
/// unlike `Encoder`, its own forward pass includes whatever pooling and postprocessing its output needs, so
/// nothing outside it reaches into the pipeline between the forward call and the embedding it returns.
pub trait SparseModel: Send + Sync {
  fn forward(&self, input: &EncoderInput) -> Result<Vec<SparseEmbedding>>;
  fn vocab_size(&self) -> usize;
  fn max_position_embeddings(&self) -> usize;
}

/// Which sparse head a checkpoint runs. `SpladeMlm` is `prithivida/Splade_PP_en_v1`'s masked-language-model head,
/// pooled by max over the sequence; `M3Linear` is `BAAI/bge-m3`'s `Linear(hidden, 1)` head, scattered into its
/// output column by each position's own input id; `SpladeTied` is `naver/splade-code-06B`'s own head, the same
/// max-over-sequence pooling as `SpladeMlm` but decoding straight off a Qwen3 backbone's tied token embedding
/// table, with no transform and no decoder bias of its own. `Family` still names the encoder underneath any of
/// the three heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SparseHead {
  SpladeMlm,
  M3Linear,
  SpladeTied,
}

/// `sparse_linear` is `ModelFiles::sparse_linear`, already resolved by `loader::discover` — the one place that
/// resolves that filename against a snapshot directory, so this does not re-derive it from a directory of its
/// own. `SparseHead::M3Linear` reads its weights from that file, separate from whatever `vb` was built over; a
/// caller that reaches this arm with no path is refused by name, the same way `M3Sparse::load` itself refuses a
/// path that does not exist. `SparseHead::SpladeMlm` ignores the argument — its head's weights are already
/// reachable through `vb`.
pub fn load_sparse(
  head: SparseHead,
  config_json: &str,
  vb: VarBuilder,
  sparse_linear: Option<&Path>,
) -> Result<Box<dyn SparseModel>> {
  match head {
    SparseHead::SpladeMlm => Ok(Box::new(sparse::SpladeSparse::load(
      serde_json::from_str(config_json)?,
      vb,
    )?)),
    SparseHead::M3Linear => {
      let sparse_linear = sparse_linear
        .ok_or_else(|| CanddingError::MissingFile(PathBuf::from(SPARSE_LINEAR_FILENAME)))?;
      Ok(Box::new(sparse::M3Sparse::load(
        serde_json::from_str(config_json)?,
        vb,
        sparse_linear,
      )?))
    }
    SparseHead::SpladeTied => Ok(Box::new(sparse::SpladeTiedSparse::load(
      serde_json::from_str(config_json)?,
      vb,
    )?)),
  }
}

#[cfg(test)]
mod tests;
