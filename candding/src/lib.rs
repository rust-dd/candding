//! Pure candle embedding models.

pub mod device;
pub mod embed;
pub mod error;
pub mod hub;
pub mod layers;
pub mod loader;
pub mod models;
pub mod pooling;
pub mod registry;
pub mod sparse;
pub mod template;
pub mod tokenizer;
pub mod weights;

pub use candle_core::DType;
pub use candle_core::Device;
pub use embed::Bm25TextEmbedding;
pub use embed::Bm25TextEmbeddingBuilder;
pub use embed::SparseTextEmbedding;
pub use embed::SparseTextEmbeddingBuilder;
pub use embed::TextEmbedding;
pub use embed::TextEmbeddingBuilder;
pub use error::CanddingError;
pub use error::Result;
pub use models::SparseHead;
pub use pooling::Pooling;
pub use registry::BackendSupport;
pub use registry::DtypeSupport;
pub use registry::Family;
pub use registry::ModelDescriptor;
pub use registry::Support;
pub use registry::WeightsFormat;
pub use registry::sparse::SparseComputation;
pub use sparse::SparseEmbedding;
