//! JinaBERT encoder as the six `jinaai/jina-embeddings-v2-*` checkpoints use it: BERT's attention tensor names
//! and post-LayerNorm residual discipline, no position table at all, a gated feed-forward with a fused
//! projection, and ALiBi — a computed per-head term added to every attention score — as the only positional
//! signal. The bias travels inside `layers::mask::AttentionMask`, which adds it where the padding floor is added,
//! so `layers::attention` needs no change; the gated product comes from `layers::mlp::GatedMlp`. Three block
//! shapes share this code and are told apart by the safetensors header, not by `config.json`.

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
