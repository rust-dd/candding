//! OpenAI CLIP's two transformers and their projections into the shared embedding space.

mod attention;
mod config;
mod layer;
mod text;
mod vision;

pub use text::ClipTextModel;
pub use vision::ClipVisionModel;

#[cfg(test)]
mod tests;
