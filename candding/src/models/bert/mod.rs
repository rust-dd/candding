//! BERT encoder as used by bge, MiniLM, gte, mxbai and snowflake-arctic.

mod attention;
mod config;
mod embeddings;
mod layer;
mod model;

pub use config::BertConfig;
pub use model::BertModel;
