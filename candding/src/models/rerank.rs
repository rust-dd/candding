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

/// Which rerank head a checkpoint runs — the two head layouts `.superpowers/sdd/phase-5-facts.md` measures across
/// Phase 5a's four checkpoints (§9's own ranking, items 1 and 2), and the `LogitScore` module the Qwen3 rerankers
/// build. Naming the head already answers "the head's shape," the first of the three per-checkpoint facts this
/// milestone's own design document calls out by name, the same way `MultiVectorHead`'s own variants already answer
/// which projection a multi-vector checkpoint runs — no separate registry field restates it.
///
/// The first two are named after each layout's own upstream `transformers` class, unlike `MultiVectorHead`'s
/// variants (which are named after the checkpoint or project that introduced them,
/// `M3Colbert`/`StanfordColbert`/`JinaColbert`): each layout is shared by checkpoints from otherwise unrelated
/// projects, so there is no single project name that would fit either one. `LogitScore` is named after its
/// sentence-transformers module, as its own paragraph below says.
///
/// `BertPooler` is `cross-encoder/ms-marco-MiniLM-L6-v2` and `jinaai/jina-reranker-v1-tiny-en`'s own shape,
/// `transformers.models.bert.modeling_bert.BertPooler`: `tanh(Dense(hidden, hidden))` over the classification
/// position — a shape candle's own encoder families never read today (`.superpowers/sdd/phase-5-facts.md`'s own
/// intro names both call sites where `bert.pooler.dense.*` is "present in the files and never requested") — then
/// `Linear(hidden, 1)` with no further activation of its own.
///
/// `RobertaClassificationHead` is `BAAI/bge-reranker-base` and `BAAI/bge-reranker-v2-m3`'s own shape, named for
/// the identical upstream class both checkpoints publish
/// (`transformers.models.roberta.modeling_roberta.RobertaClassificationHead`, reached through each checkpoint's
/// own `XLMRobertaForSequenceClassification`): `Linear(hidden, hidden)`, `tanh`, then `Linear(hidden, 1)`,
/// applied to the raw classification position directly — no separate pooler tensor exists in either checkpoint's
/// own published weights, confirmed by a header read that found zero tensors under a `pooler` filter for either
/// one (`.superpowers/sdd/phase-5-facts.md` §2.2, re-confirmed against a fresh header read in Phase 5a Part 3).
/// The arithmetic is `BertPooler`'s own composition, a `Linear(hidden, hidden)`, a `tanh` and a `Linear(hidden,
/// 1)` over the classification position; what differs is where the checkpoint stores those weights and which
/// encoder, under which prefix, sits beneath them, which is why this is a second variant rather than the same one.
/// The same head runs over the flash XLM-RoBERTa encoder (`xlm_roberta_flash`), whose sequence-classification
/// checkpoints publish the identical `classifier.dense`/`classifier.out_proj` pair
/// (`.superpowers/sdd/phase-5c-facts.md` §4).
///
/// `LogitScore` is `sentence_transformers.cross_encoder.modules.logit_score.LogitScore`, the module the Qwen3
/// rerankers' `modules.json` builds on a causal language model: the score is the logit of `true_token_id` minus the
/// logit of `false_token_id` at the prompt's last position. The two ids are data read from each checkpoint's
/// `1_LogitScore/config.json`, 9693 ("yes") and 2152 ("no") for all three sizes
/// (`.superpowers/sdd/phase-5b-facts.md` §1). `unembedding` says which matrix the two rows of those logits come
/// from, the entry's own statement of `config.json`'s `tie_word_embeddings`, which the load compares with the
/// checkpoint's.
///
/// A head serializes with a `kind` tag, `{"kind": "bert_pooler"}` or `{"kind": "logit_score", "true_token_id":
/// 9693, "false_token_id": 2152, "unembedding": "tied"}`, the shape `RerankInput` shares, on every surface that
/// prints one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum RerankHead {
  BertPooler,
  RobertaClassificationHead,
  LogitScore {
    true_token_id: u32,
    false_token_id: u32,
    unembedding: Unembedding,
  },
}

/// Which matrix a `LogitScore` head reads its two rows from: the token embedding table of a checkpoint whose output
/// projection is tied to it, or the checkpoint's own `lm_head.weight`. `Qwen/Qwen3-Reranker-0.6B` and `-4B` are tied
/// and `-8B` is not, and reading the 8B's embedding rows misses its scores by up to 10.86
/// (`.superpowers/sdd/phase-5b-facts.md` §7). A checkpoint whose `config.json` says otherwise is refused at load.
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
