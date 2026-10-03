//! The flash XLM-RoBERTa encoder of jina-colbert-v2 and jina-reranker-v2: fused QKV, post-norm blocks, and
//! rotary or learned positions per the entry's `PositionScheme`. No `model_type`, so only the registry reaches it.

mod attention;
mod config;
mod embeddings;
mod layer;
mod model;
mod position;

pub use config::XlmRobertaFlashConfig;
pub use model::XlmRobertaFlashModel;
pub use position::PositionScheme;

/// `Family::XlmRobertaFlash`'s serde name; no checkpoint publishes a `model_type`, so only the registry passes it.
pub const ARCHITECTURE: &str = "xlm_roberta_flash";
