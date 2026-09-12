//! NomicBERT encoder as `nomic-ai/nomic-embed-text-v1`, `-v1.5` and `Snowflake/snowflake-arctic-embed-m-long`
//! use it: no position table at all, every positional signal carried by rotary embeddings. The rotary base is
//! 1000 — a tenth of the 10000 most other rotary families assume — with dynamic NTK scaling for two of the three
//! checkpoints and a plain base at every length for the third. Attention reads one fused `Wqkv` projection rather
//! than three separate ones. The feed-forward is SwiGLU (`fc11(x) * silu(fc12(x))` then `fc2`, `fc12` the gate)
//! inside a post-norm block, `norm(sublayer(h) + h)`.

mod attention;
mod config;
mod embeddings;
mod layer;
mod mlp;
mod model;
mod rotary;

pub use config::NomicBertConfig;
pub use model::NomicBertModel;
