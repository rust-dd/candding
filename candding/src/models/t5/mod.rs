//! Bidirectional T5 encoder used by Sentence-T5 and GTR-T5.

mod attention;
mod config;
mod layer;
mod model;
mod precision;

pub use config::T5Config;
pub use model::T5EncoderModel;
pub(crate) use precision::resident_bytes;

#[cfg(test)]
mod tests;
