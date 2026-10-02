//! Model families implementing the `Encoder` trait.

pub mod bert;
pub mod gemma3;
pub mod gte_new;
pub mod jina_bert;
pub mod modernbert;
pub mod mpnet;
mod multi_vector;
pub mod nomic_bert;
pub mod qwen3;
mod rerank;
pub mod sparse;
pub mod xlm_roberta;
pub mod xlm_roberta_flash;

use std::path::Path;
use std::path::PathBuf;

use candle_core::DType;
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
  /// The dtype the loaded weights are in, read back from the token embedding table the encoder holds: the dtype
  /// its hidden states start in, which every later matmul weight has to match. A builder's resolved dtype is only
  /// the dtype it asked the loader for; this is the one the weights arrived in.
  fn weights_dtype(&self) -> DType;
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
      jina_bert::AlibiSlopeVariant::Canonical,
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
  /// The query-side embedding, defaulting to `forward` itself: `SpladeMlm`, `M3Linear` and `SpladeTied` weigh a
  /// query exactly like a passage, since none of the three references this crate ports carries a distinct query
  /// formula, and their own generated reference writes the same array for both columns. `MiniCoil` is the one
  /// head that overrides this: its own query path weighs every term uniformly rather than by term frequency,
  /// so it needs a real second implementation rather than the shared default.
  fn forward_query(&self, input: &EncoderInput) -> Result<Vec<SparseEmbedding>> {
    self.forward(input)
  }
  fn vocab_size(&self) -> usize;
  fn max_position_embeddings(&self) -> usize;
  /// `Encoder::weights_dtype` of the encoder the head runs on.
  fn weights_dtype(&self) -> DType;
}

/// Which sparse head a checkpoint runs; `Bm25` has no encoder and loads through `Bm25TextEmbedding` alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum SparseHead {
  /// A masked-language-model head, max-pooled over the sequence: `prithivida/Splade_PP_en_v1`.
  SpladeMlm,
  /// A `Linear(hidden, 1)` per position, scattered by token id: `BAAI/bge-m3`.
  M3Linear,
  /// `SpladeMlm`'s pooling over a Qwen3 backbone's tied embedding table: `naver/splade-code-06B`.
  SpladeTied,
  /// A per-word matrix over a private vocabulary, with a hash for unknown words: `Qdrant/minicoil-v1`.
  MiniCoil,
  /// Last-layer attention summed per word and hashed: `sentence-transformers/all-MiniLM-L6-v2`.
  Bm42,
  /// No encoder: the term-frequency half of BM25 per hashed stem, `Qdrant/bm25`.
  Bm25,
}

/// The files `SparseHead::MiniCoil` needs beyond the encoder's own config and weights: its own per-word matrix,
/// vocabulary and stopword list, all three from `Qdrant/minicoil-v1` rather than from
/// `jinaai/jina-embeddings-v2-small-en`'s own repository. The encoder's own tokenizer used to live here too,
/// read a second time to build the id-indexed token-text table `MiniCoilSparse::new` needs; it moved out to
/// `load_sparse`'s own `tokenizer_path` parameter once `SparseHead::Bm42` needed the identical table built from
/// a repository that carries no second file at all, which this struct's own shape has no room to express for a
/// head with nothing else to add. Resolving these three paths against a second snapshot directory is
/// `embed::sparse`'s own concern; this struct only carries the result.
pub struct MiniCoilFiles<'a> {
  pub matrix: &'a Path,
  pub vocab: &'a Path,
  pub stopwords: &'a Path,
}

/// `tokenizer_path` is `ModelFiles::tokenizer`, already resolved by `loader::discover` for every head alike: only
/// `SparseHead::MiniCoil` and `SparseHead::Bm42` read it here, to build the id-indexed token-text table their own
/// word reconstruction needs, but it is threaded through unconditionally rather than wrapped in an `Option` the
/// other three heads would just ignore, the same shape `config_json` and `vb` already have. `sparse_linear` is
/// `ModelFiles::sparse_linear`, resolved the same way. `SparseHead::M3Linear` reads its weights from that file,
/// separate from whatever `vb` was built over; a caller that reaches this arm with no path is refused by name,
/// the same way `M3Sparse::load` itself refuses a path that does not exist. `SparseHead::SpladeMlm` ignores the
/// argument — its head's weights are already reachable through `vb`. `SparseHead::MiniCoil` ignores
/// `sparse_linear` and instead needs `minicoil_files`: its own encoder comes from `vb`/`config_json` exactly like
/// any other family (`load_encoder("jina_bert", ..)`), but its per-word matrix, vocabulary and stopword list do
/// not, so a caller that reaches this arm with none supplied is refused by name rather than panicking on an
/// absent path deeper inside `MiniCoilSparse::new`. `SparseHead::Bm42` ignores both `sparse_linear` and
/// `minicoil_files`: it loads a plain `bert::BertModel` straight off `config_json`/`vb`, the same call
/// `load_encoder("bert", ..)` would make, spelled out directly here because `Bm42Sparse` needs the concrete
/// `BertModel` for `forward_with_attention`, an entry point the `Encoder` trait `load_encoder` returns does not
/// declare. `SparseHead::Bm25` ignores every argument and refuses outright: this function's whole contract is
/// "turn a config, a `VarBuilder` and some file paths into a `Box<dyn SparseModel>`," and `Qdrant/bm25` has none
/// of the three — no config this head reads, no tensor `vb` could build, no file path that means anything to it.
/// A caller who reaches this arm asked this function to load weights for a model that has none; the answer is a
/// named refusal, not a `Box<dyn SparseModel>` built from nothing, and not the confusing, unrelated error `vb`'s
/// own missing tensors would raise if this arm tried to proceed anyway.
pub fn load_sparse(
  head: SparseHead,
  config_json: &str,
  vb: VarBuilder,
  tokenizer_path: &Path,
  sparse_linear: Option<&Path>,
  minicoil_files: Option<MiniCoilFiles<'_>>,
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
    SparseHead::MiniCoil => {
      let files = minicoil_files.ok_or(CanddingError::MissingHeadSource)?;
      let encoder = load_encoder("jina_bert", config_json, vb)?;
      let matrix = crate::weights::npy::read(files.matrix)?;
      let vocab = sparse::minicoil::vocab::Vocab::parse(&std::fs::read_to_string(files.vocab)?)?;
      let stopwords =
        sparse::stopwords::Stopwords::parse(&std::fs::read_to_string(files.stopwords)?);
      let token_text = crate::tokenizer::token_text_from_file(tokenizer_path)?;
      Ok(Box::new(sparse::MiniCoilSparse::new(
        encoder, matrix, vocab, stopwords, token_text,
      )?))
    }
    SparseHead::Bm42 => {
      let config: bert::BertConfig = serde_json::from_str(config_json)?;
      let vocab_size = config.vocab_size;
      let bert = bert::BertModel::load(config, vb)?;
      let token_text = crate::tokenizer::token_text_from_file(tokenizer_path)?;
      Ok(Box::new(sparse::Bm42Sparse::new(
        bert, vocab_size, token_text,
      )))
    }
    SparseHead::Bm25 => Err(CanddingError::ComputedSparseModel {
      hint: "Bm25TextEmbedding::builder()".to_string(),
    }),
  }
}

pub use multi_vector::MultiVectorConventions;
pub use multi_vector::MultiVectorHead;
pub use multi_vector::MultiVectorModel;
pub use multi_vector::load_multi_vector;
pub use rerank::RerankConventions;
pub use rerank::RerankHead;
pub use rerank::RerankModel;
pub use rerank::Unembedding;
#[cfg(test)]
pub(crate) use rerank::flash_fixture;
pub use rerank::load_rerank;

#[cfg(test)]
mod tests;
