//! Public embedding APIs.

use std::sync::Mutex;

mod batching;
mod bm25;
mod builder;
mod fit;
mod image;
mod multi_vector;
mod page;
mod postprocess;
mod rerank;
mod sparse;
#[cfg(test)]
mod synthetic;
mod text;

pub use bm25::Bm25TextEmbedding;
pub use bm25::Bm25TextEmbeddingBuilder;
pub use builder::TextEmbeddingBuilder;
pub use image::ImageEmbedding;
pub use image::ImageEmbeddingBuilder;
pub use image::ImageSource;
pub use multi_vector::MultiVectorTextEmbedding;
pub use multi_vector::MultiVectorTextEmbeddingBuilder;
pub use page::MultiVectorImageEmbedding;
pub use page::MultiVectorImageEmbeddingBuilder;
pub use rerank::TextCrossEncoder;
pub use rerank::TextCrossEncoderBuilder;
pub use sparse::SparseTextEmbedding;
pub use sparse::SparseTextEmbeddingBuilder;
pub use text::TextEmbedding;

/// Serializes every Metal forward in the process: `device::auto` hands every pipeline the same ordinal-0
/// `MetalDevice` and buffer pool, and parallel forwards corrupt each other's output.
static METAL_FORWARD_LOCK: Mutex<()> = Mutex::new(());
