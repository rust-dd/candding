//! Public embedding APIs.

mod batching;
mod builder;
mod postprocess;
mod text;

pub use builder::TextEmbeddingBuilder;
pub use text::TextEmbedding;
