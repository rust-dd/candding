//! Every Rust block of `website/content/docs/concepts/`, verbatim; the functions compile and never run.

#![allow(dead_code, unused_variables)]

/// Each listed method becomes a trait method that a wrapper implements by calling the real type's own, which has no
/// such trait to fall back on, so a renamed method or a changed signature stops compiling.
macro_rules! listing {
  (pub struct $name:ident {} impl $ty:ident { $(pub fn $method:ident ($($params:tt)*) $(-> $ret:ty)?;)* }) => {
    struct Listed(candding::$name);
    trait Listing {
      $(fn $method($($params)*) $(-> $ret)?;)*
    }
    impl Listing for Listed {
      $(listing!(@delegate $ty $method ($($params)*) $(-> $ret)?);)*
    }
  };
  (@delegate $ty:ident $method:ident (&self) -> $ret:ty) => {
    fn $method(&self) -> $ret {
      candding::$ty::$method(&self.0)
    }
  };
  (@delegate $ty:ident $method:ident ($($arg:ident: $arg_ty:ty),*) -> $ret:ty) => {
    fn $method($($arg: $arg_ty),*) -> $ret {
      Listed(candding::$ty::$method($($arg),*))
    }
  };
}

#[rustfmt::skip]
mod multi_vector_embedding {
listing! {
pub struct MultiVectorEmbedding { /* one flat, row-major buffer plus the row width */ }

impl MultiVectorEmbedding {
  pub fn from_rows(dim: usize, rows: impl IntoIterator<Item = Vec<f32>>) -> Self;
  pub fn dim(&self) -> usize;
  pub fn row_count(&self) -> usize;
  pub fn is_empty(&self) -> bool;
  pub fn rows(&self) -> impl Iterator<Item = &[f32]>;
}
}
}

#[rustfmt::skip]
fn multi_vector_scoring() -> candding::Result<()> {
let model = candding::MultiVectorTextEmbedding::builder("colbert-ir/colbertv2.0").build()?;
let query = model.query_embed(&["a quick fox"], None)?;
let passage = model.passage_embed(&["The quick brown fox jumps over the lazy dog."], None)?;
let descriptor = model.descriptor();
let score = candding::multi_vector::late_interaction_score_for(
  descriptor.score_reduction,
  &query[0],
  &passage[0],
  descriptor.masked_document_row_fill,
);
Ok(())
}

#[rustfmt::skip]
mod pipeline {
use candding::DType;
use candding::Result;
use candle_core::Tensor;

pub struct EncoderInput<'a> {
  pub input_ids: &'a Tensor,
  pub attention_mask: &'a Tensor,
  pub token_type_ids: &'a Tensor,
  pub lengths: &'a [usize],
}

pub trait Encoder: Send + Sync {
  fn forward(&self, input: &EncoderInput) -> Result<Tensor>;
  fn hidden_size(&self) -> usize;
  fn max_position_embeddings(&self) -> usize;
  fn weights_dtype(&self) -> DType;
}

use candding::models::Encoder as Real;
use candding::models::EncoderInput as RealInput;

/// The page's fields are the real struct's, by name and type, in both directions.
fn input<'a>(real: &RealInput<'a>) -> EncoderInput<'a> {
  let RealInput { input_ids, attention_mask, token_type_ids, lengths } = *real;
  EncoderInput { input_ids, attention_mask, token_type_ids, lengths }
}

struct Page(Box<dyn Encoder>);
struct Crate(Box<dyn Real>);

/// The real trait's every method has a page method of the same signature.
impl Real for Page {
  fn forward(&self, real: &RealInput) -> Result<Tensor> { self.0.forward(&input(real)) }
  fn hidden_size(&self) -> usize { self.0.hidden_size() }
  fn max_position_embeddings(&self) -> usize { self.0.max_position_embeddings() }
  fn weights_dtype(&self) -> DType { self.0.weights_dtype() }
}

/// The page trait's every method has a real method of the same signature.
impl Encoder for Crate {
  fn forward(&self, page: &EncoderInput) -> Result<Tensor> {
    let EncoderInput { input_ids, attention_mask, token_type_ids, lengths } = *page;
    self.0.forward(&RealInput { input_ids, attention_mask, token_type_ids, lengths })
  }
  fn hidden_size(&self) -> usize { self.0.hidden_size() }
  fn max_position_embeddings(&self) -> usize { self.0.max_position_embeddings() }
  fn weights_dtype(&self) -> DType { self.0.weights_dtype() }
}
}

#[rustfmt::skip]
fn rerank_scoring() -> candding::Result<()> {
let model = candding::TextCrossEncoder::builder("BAAI/bge-reranker-base").build()?;
let query = "how many people live in berlin";
let documents = ["Berlin has a population of 3.5 million.", "The capital of France is Paris."];
let scores = model.rerank(query, &documents, None)?;
let counts = model.pair_token_count(query, &documents)?;

let mut ranked: Vec<(usize, candding::RerankScore)> = scores.into_iter().enumerate().collect();
ranked.sort_by_key(|&(_, score)| std::cmp::Reverse(score));
Ok(())
}

#[rustfmt::skip]
mod sparse_embedding {
pub struct SparseEmbedding {
  pub indices: Vec<u32>,
  pub values: Vec<f32>,
}

/// The page's fields are the real struct's, by name and type, in both directions.
fn same(real: candding::SparseEmbedding) -> SparseEmbedding {
  let candding::SparseEmbedding { indices, values } = real;
  SparseEmbedding { indices, values }
}
}

#[rustfmt::skip]
fn bm25_scoring() {
let model = candding::Bm25TextEmbedding::builder().build();
let passage = model.passage_embed(&["The quick brown fox jumps over the lazy dog."]);
let query = model.query_embed(&["a quick fox"]);
}

#[rustfmt::skip]
fn sparse_scoring() -> candding::Result<()> {
let model = candding::SparseTextEmbedding::builder("prithivida/Splade_PP_en_v1").build()?;
let query = model.query_embed(&["a quick fox"], None)?;
let passage = model.passage_embed(&["The quick brown fox jumps over the lazy dog."], None)?;
let score = query[0].dot(&passage[0]);
Ok(())
}

#[rustfmt::skip]
fn rerank_instruction() -> candding::Result<()> {
let model = candding::TextCrossEncoder::builder("Qwen/Qwen3-Reranker-0.6B").build()?;
let instruction = "Given a question about geography, judge whether the passage names the correct city";
let scores = model.rerank_with_instruction("What is the capital of China?", &["The capital of China is Beijing."], instruction, None)?;
Ok(())
}
