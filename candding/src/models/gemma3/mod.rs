//! Gemma3 text encoder with bidirectional attention, as EmbeddingGemma uses it: sliding and global layers,
//! two rotary bases, `1 + w` norms, GeGLU, mean pooling and Dense modules outside.

mod attention;
mod config;
mod layer;
mod model;

pub use config::Gemma3Config;
pub use config::LayerType;
pub use model::Gemma3Model;
