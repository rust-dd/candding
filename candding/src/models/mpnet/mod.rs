//! MPNet encoder as `all-mpnet-base-v2` uses it: BERT's feed-forward, RoBERTa position numbering,
//! no token-type table, and a learned relative position bias added to the scores after the scale.

mod attention;
mod bias;
mod config;
mod embeddings;
mod layer;
mod model;

pub use config::MPNetConfig;
pub use model::MPNetModel;
