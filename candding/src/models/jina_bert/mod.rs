//! JinaBERT encoder (`jina-embeddings-v2-*`): BERT names, a fused gated feed-forward, and ALiBi as the only
//! positional signal; three block shapes, told apart by the safetensors header.

mod alibi;
mod attention;
mod config;
mod embeddings;
mod layer;
mod mlp;
mod model;
mod variant;

pub use alibi::AlibiSlopeVariant;
pub use config::JinaBertConfig;
pub use model::JinaBertModel;
