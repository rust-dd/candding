//! The flash XLM-RoBERTa encoder of `jinaai/xlm-roberta-flash-implementation` and of the checkpoints that bundle a
//! copy of it: `jinaai/jina-colbert-v2`, whose `config.json` names that repository's code, and
//! `jinaai/jina-reranker-v2-base-multilingual`, which carries its own. Both publish one fused query/key/value
//! projection per layer, post-norm blocks, an `emb_ln` beside the embeddings, and the tokenizer and vocabulary of
//! XLM-RoBERTa, under tensor names `models::xlm_roberta` does not read. They differ in how tokens are numbered:
//! `jina-colbert-v2` rotates the query and key inside attention and has no position table, and the reranker adds a
//! learned table numbered from `pad_token_id + 1`, the numbering `models::xlm_roberta` already implements and this
//! family reuses. Which one a checkpoint runs is its registry entry's `PositionScheme`, compared at load with the
//! `position_embedding_type` its `config.json` names (`.superpowers/sdd/phase-4-facts.md` §3,
//! `.superpowers/sdd/phase-5c-facts.md` §4).
//!
//! Neither checkpoint's `config.json` carries a `model_type`, so this family wires into neither
//! `models::load_encoder` nor `Family::from_model_type`: both dispatch by that string. A head reaches it from its
//! registry entry instead, `models::multi_vector::jina_colbert::JinaColbert` through `models::load_multi_vector`'s
//! `JinaColbert` arm and `models::rerank`'s `RobertaClassificationHead` through `ARCHITECTURE`, the key the rerank
//! builder hands `models::load_rerank` for an entry whose family is `Family::XlmRobertaFlash`.

mod attention;
mod config;
mod embeddings;
mod layer;
mod model;
mod position;

pub use config::XlmRobertaFlashConfig;
pub use model::XlmRobertaFlashModel;
pub use position::PositionScheme;

/// The architecture key `models::load_rerank` reaches this family by: `Family::XlmRobertaFlash`'s serde name. No
/// checkpoint of the family publishes a `model_type`, so `loader::read_architecture` never returns it, and the rerank
/// builder hands it over from the registry entry's family, the bypass `jinaai/jina-colbert-v2`'s head takes by head.
pub const ARCHITECTURE: &str = "xlm_roberta_flash";
