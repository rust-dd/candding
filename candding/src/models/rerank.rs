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
//! `BAAI/bge-reranker-v2-m3` (both `Family::XlmRoberta`).

mod bert_pooler;
mod roberta_classification;

use serde::Deserialize;
use serde::Serialize;

use super::EncoderInput;
use super::jina_bert;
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
}

/// Which rerank head a checkpoint runs — the two arithmetic shapes `.superpowers/sdd/phase-5-facts.md` measures
/// across this phase's four checkpoints (§9's own ranking, items 1 and 2). Naming the head already answers "the
/// head's shape," the first of the three per-checkpoint facts this milestone's own design document calls out by
/// name, the same way `MultiVectorHead`'s own variants already answer which projection arithmetic a multi-vector
/// checkpoint runs — no separate registry field restates it.
///
/// Named after each shape's own upstream `transformers` class, unlike `MultiVectorHead`'s variants (which are
/// named after the checkpoint or project that introduced them, `M3Colbert`/`StanfordColbert`/`JinaColbert`):
/// both of *this* enum's shapes are shared verbatim, arithmetic and all, by checkpoints from otherwise unrelated
/// projects, so there is no single project name that would fit either one.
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RerankHead {
  BertPooler,
  RobertaClassificationHead,
}

/// Builds a `Box<dyn RerankModel>` for a head, parallel to `load_multi_vector`. `model_type` is
/// `loader::read_architecture`'s own resolved key (`"bert"`, `"jina_bert"`, …) rather than a `registry::Family`:
/// `models` cannot depend on the registry (the dependency runs the other way — `registry::rerank::entry` already
/// imports `RerankHead` from this module, the same asymmetry `models::multi_vector`'s own doc states for
/// `MultiVectorEntry`), and a plain string is exactly what `models::load_encoder` already takes for the same
/// reason, so `BertPooler` reuses that convention rather than inventing a second one. `score_activation` is
/// `registry::rerank::RerankEntry::score_activation`, carried in rather than assumed, since which of
/// `ScoreActivation`'s two variants a checkpoint's own reference produces is exactly the trap this milestone's
/// own brief names by name. `jina_alibi_variant` is `RerankEntry::alibi_variant`, the same "carried, not assumed"
/// discipline for a `Family::JinaBert` fact invisible in both the weights and `config.json` — see
/// `bert_pooler::BertPoolerRerank::load`'s own doc for what it means and
/// `.superpowers/sdd/jina-bert-narrow-head-report.md` for the measured evidence it exists to encode.
///
/// `RerankHead::RobertaClassificationHead` has a real implementation as of Phase 5a Part 3
/// (`roberta_classification::RobertaClassificationRerank`), the "prove one shape, then the sibling is nearly
/// free" second half `docs/superpowers/specs/2026-09-22-candding-phase-5a-design.md` states for the milestone as
/// a whole. The match stays exhaustive over `RerankHead`, so a third variant added later fails to compile here
/// until this function says what it does with it, rather than silently reaching this arm at runtime for a head
/// that should already work.
pub fn load_rerank(
  head: RerankHead,
  model_type: &str,
  config_json: &str,
  vb: candle_nn::VarBuilder,
  score_activation: ScoreActivation,
  jina_alibi_variant: Option<jina_bert::AlibiSlopeVariant>,
) -> Result<Box<dyn RerankModel>> {
  match head {
    RerankHead::BertPooler => Ok(Box::new(bert_pooler::BertPoolerRerank::load(
      model_type,
      config_json,
      vb,
      score_activation,
      jina_alibi_variant,
    )?)),
    RerankHead::RobertaClassificationHead => Ok(Box::new(
      roberta_classification::RobertaClassificationRerank::load(
        model_type,
        config_json,
        vb,
        score_activation,
      )?,
    )),
  }
}

#[cfg(test)]
mod tests;
