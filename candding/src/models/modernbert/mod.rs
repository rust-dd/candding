//! ModernBERT encoder as `Alibaba-NLP/gte-modernbert-base` publishes it: rotary positions over two bases,
//! alternating global and local-window attention, a fused `Wqkv` and a GeGLU pre-norm block.

mod attention;
mod config;
mod embeddings;
mod layer;
mod mlp;
mod model;

pub use config::ModernBertConfig;
pub use model::ModernBertModel;
