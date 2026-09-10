//! BERT encoder as used by bge, MiniLM, gte, mxbai, snowflake-arctic and multilingual-e5-small. Its config and its
//! block are `pub(crate)` because `models::xlm_roberta` builds on both.

mod attention;
pub(crate) mod config;
mod embeddings;
pub(crate) mod layer;
mod model;

pub use config::BertConfig;
pub use model::BertModel;
