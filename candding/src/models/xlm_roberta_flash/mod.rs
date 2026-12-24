//! Flash XLM-RoBERTa with fused QKV and post-norm blocks. Jina v3 adds task-specific LoRA weights to the
//! rotary encoder. The plain retrieval and reranking heads select their position scheme through the registry.

mod attention;
mod config;
mod embeddings;
mod jina_v3;
mod layer;
mod lora;
mod model;
mod position;

pub use config::XlmRobertaFlashConfig;
pub(crate) use jina_v3::DEFAULT_MAX_LENGTH;
pub use jina_v3::JinaV3Model;
pub use model::XlmRobertaFlashModel;
pub use position::PositionScheme;

/// The plain flash encoder key supplied by the retrieval and reranking registries.
pub const ARCHITECTURE: &str = "xlm_roberta_flash";

/// Native dispatch key for the Jina v3 task-adapted dense encoder.
pub const LORA_ARCHITECTURE: &str = "xlm_roberta_lora";
pub(crate) const LORA_CLASS: &str =
  "jinaai/xlm-roberta-flash-implementation--modeling_lora.XLMRobertaLoRA";
