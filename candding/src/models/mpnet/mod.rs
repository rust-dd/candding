//! MPNet encoder as `sentence-transformers/all-mpnet-base-v2` uses it: BERT's feed-forward half under different
//! attention tensor names, no token-type table, RoBERTa's position numbering, and a learned relative position bias
//! added to the attention scores after the scale. The numbering comes from `models::xlm_roberta::embeddings`; the
//! blocks are this family's own, because four of the five attention tensor paths differ from BERT's and the bias
//! is not BERT's attention.

mod attention;
mod bias;
mod config;
mod embeddings;
mod layer;
mod model;

pub use config::MPNetConfig;
pub use model::MPNetModel;
