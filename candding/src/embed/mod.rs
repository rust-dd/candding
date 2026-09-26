//! Public embedding APIs.

use std::sync::Mutex;

mod batching;
mod bm25;
mod builder;
mod multi_vector;
mod postprocess;
mod rerank;
mod sparse;
#[cfg(test)]
mod synthetic;
mod text;

pub use bm25::Bm25TextEmbedding;
pub use bm25::Bm25TextEmbeddingBuilder;
pub use builder::TextEmbeddingBuilder;
pub use multi_vector::MultiVectorTextEmbedding;
pub use multi_vector::MultiVectorTextEmbeddingBuilder;
pub use rerank::TextCrossEncoder;
pub use rerank::TextCrossEncoderBuilder;
pub use sparse::SparseTextEmbedding;
pub use sparse::SparseTextEmbeddingBuilder;
pub use text::TextEmbedding;

/// Serializes every Metal forward either pipeline issues, dense or sparse. The hazard candle's allocator source
/// describes is scoped to one `MetalDevice`, and `device::auto` hands every caller in the process the same
/// ordinal-0 device: a `TextEmbedding` and a `SparseTextEmbedding` built independently still end up sharing one
/// `MetalDevice` and its buffer pool, with no handle either one holds that says so. One GPU runs one forward at
/// a time regardless, so a single process-wide lock costs nothing measurable and covers every way a device can
/// be shared. `justfile`'s `test-metal` recipe records the failure this closes: golden modules built from their
/// own independent `device::auto()` calls, never a shared handle, corrupted each other's output in parallel
/// until one lock covered every instance rather than one type's own instances.
static METAL_FORWARD_LOCK: Mutex<()> = Mutex::new(());
