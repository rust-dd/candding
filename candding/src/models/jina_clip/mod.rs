//! Jina CLIP v1 pairs a mean-pooled JinaBERT text encoder with an EVA-02 vision transformer.

mod config;
mod layer;
mod rotary;
mod text;
mod vision;

pub use text::JinaTextModel;
pub use vision::JinaVisionModel;

#[cfg(test)]
mod tests;
