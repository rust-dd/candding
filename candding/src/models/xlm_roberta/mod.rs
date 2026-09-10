//! XLM-RoBERTa encoder as multilingual-e5 and bge-m3 use it: BERT's blocks with position ids that start at
//! `pad_token_id + 1` and are derived from the row lengths. The config fields, the attention block and the MLP
//! come from `models::bert`; the position numbering, the sequence limit and the load loop live here.

mod config;
mod embeddings;
mod model;

pub use config::XlmRobertaConfig;
pub use model::XlmRobertaModel;
