//! XLM-RoBERTa encoder (multilingual-e5, bge-m3, paraphrase-multilingual-mpnet): BERT's blocks with position
//! ids derived from the token ids, starting at `pad_token_id + 1`; `models::mpnet` reuses the numbering.

mod config;
pub(crate) mod embeddings;
mod model;

pub use config::XlmRobertaConfig;
pub use model::XlmRobertaModel;
