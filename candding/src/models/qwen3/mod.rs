//! Qwen3 decoder used as an embedder: causal attention, last-token pooling outside, EOS appended by the tokenizer.

mod attention;
mod config;
mod layer;
mod model;

pub use config::Qwen3Config;
pub use model::Qwen3Model;
