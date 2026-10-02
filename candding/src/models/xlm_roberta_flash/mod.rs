//! The flash XLM-RoBERTa encoder of `jinaai/jina-colbert-v2` and `jinaai/jina-reranker-v2-base-multilingual`: fused
//! query, key and value projections, post-norm blocks and XLM-RoBERTa's tokenizer, with rotary or learned positions per
//! the entry's `PositionScheme`. Neither `config.json` has a `model_type`, so only a registry entry reaches it.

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
