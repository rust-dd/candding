//! GTE "new" encoder (`model_type: "new"`; gte-multilingual-base, gte-base-en-v1.5): an NTK-rescaled rotary
//! table built once, a biased fused `qkv_proj`, a gated feed-forward and post-norm blocks.

mod attention;
mod config;
mod embeddings;
mod layer;
mod mlp;
mod model;

pub use config::GteNewConfig;
pub use config::RopeScaling;
pub use model::GteNewModel;
