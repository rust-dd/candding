//! XLM-RoBERTa encoder as multilingual-e5, bge-m3 and paraphrase-multilingual-mpnet-base-v2 use it: BERT's blocks
//! with position ids that start at `pad_token_id + 1` and are derived from the row lengths. The config fields, the
//! attention block and the MLP come from `models::bert`; the position numbering, the sequence limit and the load
//! loop live here, and `models::mpnet` borrows the numbering because MPNet uses the same rule with the same
//! literals.

mod config;
pub(crate) mod embeddings;
mod model;

pub use config::XlmRobertaConfig;
pub use model::XlmRobertaModel;
