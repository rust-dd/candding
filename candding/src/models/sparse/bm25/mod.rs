//! `Qdrant/bm25`'s text pipeline, transcribed from fastembed. No network runs, so it is no `SparseModel`.
//! English only: the stemmer and the bundled stopwords are English, where the reference offers eighteen languages.

mod pipeline;
mod term_frequency;
mod tokenizer;

pub(crate) use pipeline::embed_document;
pub(crate) use pipeline::embed_query;
