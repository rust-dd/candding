//! The rerank trait and its dispatch, parallel to `MultiVectorModel`/`load_multi_vector` and `SparseModel`/
//! `load_sparse` in the parent module: a fourth output kind, one score per (query, document) pair rather than a
//! vector or a matrix. Split into its own file purely to keep `models/mod.rs` under the house 300-line cap —
//! every item here is re-exported from that module, so `candding::models::RerankModel` and friends are
//! unaffected by which file defines them.
//!
//! `RerankHead::BertPooler` has a real implementation as of Phase 5a Part 2 (`bert_pooler::BertPoolerRerank`),
//! serving both `cross-encoder/ms-marco-MiniLM-L6-v2` (`Family::Bert`) and `jinaai/jina-reranker-v1-tiny-en`
//! (`Family::JinaBert`); `RerankHead::RobertaClassificationHead` has a real implementation as of Phase 5a Part 3
//! (`roberta_classification::RobertaClassificationRerank`), serving `BAAI/bge-reranker-base` and
//! `BAAI/bge-reranker-v2-m3` (both `Family::XlmRoberta`); `RerankHead::LogitScore` has one as of Phase 5b Part 2
//! (`logit_score::LogitScoreRerank`), for the Qwen3 rerankers (`Family::Qwen3`).

mod bert_pooler;
#[cfg(test)]
pub(crate) mod flash_fixture;
mod logit_score;
mod roberta_classification;

use candle_core::DType;
use serde::Deserialize;
use serde::Serialize;

use super::EncoderInput;
use super::jina_bert;
use super::xlm_roberta_flash;
use crate::error::Result;
use crate::rerank::RerankScore;
use crate::rerank::ScoreActivation;

/// A rerank head produces one `RerankScore` per row of an already pair-tokenized batch. Unlike
/// `MultiVectorModel`'s own `forward`/`forward_query` pair, this trait declares no second entry point for the
/// query and document roles: `EncoderInput::token_type_ids` already distinguishes the two segments within each
/// row (`.superpowers/sdd/phase-5-facts.md`'s own intro — every family this phase needs already reads that
/// field), so it is the tokenizer, not the model, that tells query and document apart, once, at encode time
/// (`crate::tokenizer::TextTokenizer::encode_pairs`) — there is only ever one forward pass over an
/// already-assembled pair, never a second call for "the query alone."
pub trait RerankModel: Send + Sync {
  fn forward(&self, input: &EncoderInput) -> Result<Vec<RerankScore>>;
  fn max_position_embeddings(&self) -> usize;
  /// `Encoder::weights_dtype` of the encoder the head runs on.
  fn weights_dtype(&self) -> DType;
}

/// Which rerank head a checkpoint runs, serialized with a `kind` tag such as `{"kind": "bert_pooler"}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum RerankHead {
  /// `tanh(Linear(hidden, hidden))` over the first position, then `Linear(hidden, 1)`, from the checkpoint's
  /// `bert.pooler.dense` and `classifier`.
  BertPooler,
  /// The same arithmetic from `classifier.dense` and `classifier.out_proj`, with no pooler tensor.
  RobertaClassificationHead,
  /// The logit of `true_token_id` minus that of `false_token_id` at the prompt's last position: the Qwen3 rerankers.
  LogitScore {
    true_token_id: u32,
    false_token_id: u32,
    unembedding: Unembedding,
  },
}

/// Which matrix a `LogitScore` head reads its two rows from: the tied embedding table, or `lm_head.weight` for
/// `Qwen/Qwen3-Reranker-8B`; a `config.json` that disagrees is refused at load.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Unembedding {
  Tied,
  Untied,
}

impl Unembedding {
  /// The serde name, `tied` or `untied`, which errors print.
  pub fn name(self) -> &'static str {
    match self {
      Unembedding::Tied => "tied",
      Unembedding::Untied => "untied",
    }
  }
}

/// The per-checkpoint facts `load_rerank` builds a head from, copied out of a registry entry by
/// `embed::rerank::build::conventions_from_descriptor`. `models` cannot depend on `registry::rerank` (the
/// dependency runs the other way, as `MultiVectorConventions`' own doc states for its catalog), so this is the
/// minimal set of fields the heads read, not the descriptor itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RerankConventions {
  pub head: RerankHead,
  /// `registry::rerank::RerankEntry::score_activation`: whether the head returns its raw logit or a sigmoid of it.
  pub score_activation: ScoreActivation,
  /// `registry::rerank::RerankEntry::alibi_variant`: the ALiBi slope formula of a `Family::JinaBert` encoder,
  /// `None` for the family's canonical one and for every encoder without ALiBi.
  pub alibi_variant: Option<jina_bert::AlibiSlopeVariant>,
  /// `registry::rerank::RerankEntry::position_scheme`: how a `Family::XlmRobertaFlash` encoder numbers its tokens,
  /// `None` for every other family. The `RobertaClassificationHead` arm hands it to that encoder's load, which
  /// refuses a `config.json` that names another scheme, or none.
  pub position_scheme: Option<xlm_roberta_flash::PositionScheme>,
}

/// Builds a `Box<dyn RerankModel>` for a head, parallel to `load_multi_vector`. `model_type` is
/// `loader::read_architecture`'s own resolved key (`"bert"`, `"jina_bert"`, …) rather than a `registry::Family`:
/// `models` cannot depend on the registry, and a plain string is exactly what `models::load_encoder` already takes
/// for the same reason. Every field of `conventions` reaches the head that reads it: `score_activation` every head,
/// the token ids and the unembedding the `LogitScore` head, `alibi_variant` the `BertPooler` head's JinaBERT encoder (see `bert_pooler::BertPoolerRerank::load` and
/// `.superpowers/sdd/jina-bert-narrow-head-report.md` for the measured evidence it encodes), and `position_scheme`
/// the `RobertaClassificationHead`'s flash encoder, which `model_type` names as `xlm_roberta_flash::ARCHITECTURE`.
///
/// The match stays exhaustive over `RerankHead`, so a variant added later fails to compile here until this
/// function says what it does with it.
pub fn load_rerank(
  model_type: &str,
  config_json: &str,
  vb: candle_nn::VarBuilder,
  conventions: RerankConventions,
) -> Result<Box<dyn RerankModel>> {
  match conventions.head {
    RerankHead::BertPooler => Ok(Box::new(bert_pooler::BertPoolerRerank::load(
      model_type,
      config_json,
      vb,
      conventions.score_activation,
      conventions.alibi_variant,
    )?)),
    RerankHead::RobertaClassificationHead => Ok(Box::new(
      roberta_classification::RobertaClassificationRerank::load(
        model_type,
        config_json,
        vb,
        conventions.score_activation,
        conventions.position_scheme,
      )?,
    )),
    RerankHead::LogitScore {
      true_token_id,
      false_token_id,
      unembedding,
    } => Ok(Box::new(logit_score::LogitScoreRerank::load(
      model_type,
      config_json,
      vb,
      [true_token_id, false_token_id],
      unembedding,
      conventions.score_activation,
    )?)),
  }
}

#[cfg(test)]
mod tests;
