//! GTE "new" encoder as `Alibaba-NLP/gte-multilingual-base` and `Alibaba-NLP/gte-base-en-v1.5` publish it under
//! `model_type: "new"`: no position table at all, every positional signal carried by a full rotary table built
//! once at construction with an NTK rescale that is unconditional rather than length-gated — the model's
//! ordinary table, not a past-the-trained-length branch. Attention reads one fused `qkv_proj` that carries a
//! bias, the opposite of NomicBERT's bias-free fusion. The feed-forward is gated (`down(act(gate(x)) * up(x))`)
//! with the activated half SECOND in the fused `up_gate_proj`, the opposite of ModernBERT's `Wi`. Every block is
//! post-norm, and every LayerNorm in the family carries a bias. `type_vocab_size` tells the two checkpoints
//! apart: `0` (en-v1.5) builds no token-type table at all, `1` (mGTE) builds and adds a real one-row table.

mod attention;
mod config;
mod embeddings;
mod layer;
mod mlp;
mod model;

pub use config::GteNewConfig;
pub use config::RopeScaling;
pub use model::GteNewModel;
