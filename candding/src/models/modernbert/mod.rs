//! ModernBERT encoder as `Alibaba-NLP/gte-modernbert-base` publishes it: no position table at all, every
//! positional signal carried by rotary embeddings over two bases — a higher one for global layers, a lower one
//! for local layers. Attention alternates every `global_attn_every_n_layers`-th layer (layer 0 included) between
//! attending globally and attending inside a local window sized from `local_attention`. Attention reads one
//! fused `Wqkv` projection rather than three separate ones. The feed-forward is GeGLU (the activated half of
//! `Wi`'s output times the raw half, then `Wo`) inside a pre-norm block with two residuals and a final norm after
//! the last layer; layer 0 alone has no attention norm, since the embeddings' own norm already ran just before it.

mod attention;
mod config;
mod embeddings;
mod layer;
mod mlp;
mod model;

pub use config::ModernBertConfig;
pub use model::ModernBertModel;
