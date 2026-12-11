//! Dense text embeddings.

use candle_core::DType;
use candle_core::Device;

mod input;
mod run;

use input::Input;

use super::builder::TextEmbeddingBuilder;
use crate::error::Result;
use crate::layers::dense::Dense;
use crate::models::Encoder;
use crate::registry::ModelDescriptor;
use crate::tokenizer::TextTokenizer;

/// A loaded dense model. On Metal every forward pass in the process is serialized behind one lock; on the CPU,
/// calls from separate threads run concurrently.
pub struct TextEmbedding {
  encoder: Box<dyn Encoder>,
  tokenizer: TextTokenizer,
  dense: Vec<Dense>,
  descriptor: ModelDescriptor,
  device: Device,
  dtype: DType,
  batch_size: usize,
}

impl TextEmbedding {
  pub fn builder(spec: impl Into<String>) -> TextEmbeddingBuilder {
    TextEmbeddingBuilder::new(spec)
  }

  pub(crate) fn new(
    encoder: Box<dyn Encoder>,
    tokenizer: TextTokenizer,
    dense: Vec<Dense>,
    descriptor: ModelDescriptor,
    device: Device,
    dtype: DType,
    batch_size: usize,
  ) -> Self {
    Self {
      encoder,
      tokenizer,
      dense,
      descriptor,
      device,
      dtype,
      batch_size,
    }
  }

  pub fn descriptor(&self) -> &ModelDescriptor {
    &self.descriptor
  }

  pub fn dim(&self) -> usize {
    self.descriptor.dim
  }

  pub fn max_length(&self) -> usize {
    self.tokenizer.max_length()
  }

  pub fn device(&self) -> &Device {
    &self.device
  }

  pub fn dtype(&self) -> DType {
    self.dtype
  }

  /// Dtype of the token embedding rows. Q8_0 GGUF stores quantized weights and returns F32 rows.
  /// Individual projections may have another dtype, such as T5's F32 feed-forward output in an F16 load.
  pub fn weights_dtype(&self) -> DType {
    self.encoder.weights_dtype()
  }

  /// Embeds without a role, using the original weights when the model also has task adapters.
  pub fn embed<S: AsRef<str>>(
    &self,
    texts: &[S],
    batch_size: Option<usize>,
  ) -> Result<Vec<Vec<f32>>> {
    self.run(texts, Input::Plain, None, batch_size)
  }

  pub fn embed_dim<S: AsRef<str>>(
    &self,
    texts: &[S],
    dim: usize,
    batch_size: Option<usize>,
  ) -> Result<Vec<Vec<f32>>> {
    self.run(texts, Input::Plain, Some(dim), batch_size)
  }

  /// Applies the named task's input prefix and trained adapter. Jina v3 accepts `retrieval.query`,
  /// `retrieval.passage`, `separation`, `classification` and `text-matching`.
  pub fn embed_with_task<S: AsRef<str>>(
    &self,
    texts: &[S],
    task: &str,
    dim: Option<usize>,
    batch_size: Option<usize>,
  ) -> Result<Vec<Vec<f32>>> {
    self.run(texts, Input::Task(task), dim, batch_size)
  }

  pub fn query_embed<S: AsRef<str>>(
    &self,
    texts: &[S],
    batch_size: Option<usize>,
  ) -> Result<Vec<Vec<f32>>> {
    self.run(texts, Input::Query(None), None, batch_size)
  }

  pub fn query_embed_dim<S: AsRef<str>>(
    &self,
    texts: &[S],
    dim: usize,
    batch_size: Option<usize>,
  ) -> Result<Vec<Vec<f32>>> {
    self.run(texts, Input::Query(None), Some(dim), batch_size)
  }

  /// Replaces the descriptor's default instruction for instruct-style query templates.
  pub fn query_embed_with_instruction<S: AsRef<str>>(
    &self,
    texts: &[S],
    instruction: &str,
    batch_size: Option<usize>,
  ) -> Result<Vec<Vec<f32>>> {
    self.run(texts, Input::Query(Some(instruction)), None, batch_size)
  }

  pub fn passage_embed<S: AsRef<str>>(
    &self,
    texts: &[S],
    batch_size: Option<usize>,
  ) -> Result<Vec<Vec<f32>>> {
    self.run(texts, Input::Passage, None, batch_size)
  }

  pub fn passage_embed_dim<S: AsRef<str>>(
    &self,
    texts: &[S],
    dim: usize,
    batch_size: Option<usize>,
  ) -> Result<Vec<Vec<f32>>> {
    self.run(texts, Input::Passage, Some(dim), batch_size)
  }

  /// Token counts per text after truncation, special tokens included, without templates.
  pub fn token_count<S: AsRef<str>>(&self, texts: &[S]) -> Result<Vec<usize>> {
    self.count(texts, Input::Plain)
  }

  /// Counts with the prefix that `embed_with_task` applies.
  pub fn token_count_with_task<S: AsRef<str>>(
    &self,
    texts: &[S],
    task: &str,
  ) -> Result<Vec<usize>> {
    self.count(texts, Input::Task(task))
  }

  /// Counts with the query prefix or instruction that `query_embed` applies.
  pub fn query_token_count<S: AsRef<str>>(&self, texts: &[S]) -> Result<Vec<usize>> {
    self.count(texts, Input::Query(None))
  }

  pub fn query_token_count_with_instruction<S: AsRef<str>>(
    &self,
    texts: &[S],
    instruction: &str,
  ) -> Result<Vec<usize>> {
    self.count(texts, Input::Query(Some(instruction)))
  }

  pub fn passage_token_count<S: AsRef<str>>(&self, texts: &[S]) -> Result<Vec<usize>> {
    self.count(texts, Input::Passage)
  }
}

#[cfg(test)]
mod tests;
