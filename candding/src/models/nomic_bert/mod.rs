//! NomicBERT encoder (nomic-embed-text v1 and v1.5, snowflake-arctic-embed-m-long): rotary positions at base
//! 1000 with dynamic NTK scaling for two checkpoints, a fused `Wqkv`, and a SwiGLU post-norm block.

mod attention;
mod config;
mod embeddings;
mod layer;
mod mlp;
mod model;
mod rotary;

pub use config::NomicBertConfig;
pub use model::NomicBertModel;
