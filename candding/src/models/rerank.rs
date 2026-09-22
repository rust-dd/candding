//! The rerank trait and its dispatch, parallel to `MultiVectorModel`/`load_multi_vector` and `SparseModel`/
//! `load_sparse` in the parent module: a fourth output kind, one score per (query, document) pair rather than a
//! vector or a matrix. Split into its own file purely to keep `models/mod.rs` under the house 300-line cap —
//! every item here is re-exported from that module, so `candding::models::RerankModel` and friends are
//! unaffected by which file defines them.
//!
//! No head implements `RerankModel` yet: this part of Phase 5a registers the shape only; see `load_rerank`'s own
//! doc for why every arm still refuses.

use serde::Deserialize;
use serde::Serialize;

use super::EncoderInput;
use crate::error::CanddingError;
use crate::error::Result;
use crate::rerank::RerankScore;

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
/// one (`.superpowers/sdd/phase-5-facts.md` §2.2). Same final shape as `BertPooler` — one number — different
/// arithmetic, which is the whole reason this is two variants rather than one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RerankHead {
  BertPooler,
  RobertaClassificationHead,
}

/// Builds a `Box<dyn RerankModel>` for a head, parallel to `load_multi_vector`. Every arm refuses today: this
/// part of Phase 5a lays the type, trait, registry and pair tokenization with no head implementation behind
/// either variant, by design, rather than guessing at a signature (a config path, which of `ScoreActivation`'s
/// two variants to apply, the classifier tensor's own prefix inside `vb`) no real head is here yet to receive —
/// seeing what each real head this milestone adds actually needs is the point of building them after this part,
/// not before it, the identical reasoning `load_multi_vector`'s own first part gave for its two variants. The
/// match stays exhaustive over `RerankHead`, so a third variant added later fails to compile here until this
/// function says what it does with it, rather than silently reaching this arm at runtime for a head that should
/// already work.
pub fn load_rerank(head: RerankHead) -> Result<Box<dyn RerankModel>> {
  match head {
    RerankHead::BertPooler => Err(CanddingError::RerankHeadUnimplemented(
      "bert_pooler".to_string(),
    )),
    RerankHead::RobertaClassificationHead => Err(CanddingError::RerankHeadUnimplemented(
      "roberta_classification_head".to_string(),
    )),
  }
}

#[cfg(test)]
mod tests;
