//! Task-conditioned dense encoders. The order of the checkpoint's tasks indexes its adapter weights.

use candle_core::Tensor;

use super::EncoderInput;
use crate::Pooling;
use crate::Result;

pub(crate) const QUERY_TASK: &str = "retrieval.query";
pub(crate) const PASSAGE_TASK: &str = "retrieval.passage";

pub struct EmbeddingTask {
  pub name: String,
  /// Text inserted verbatim before the user's input when this adapter is active.
  pub prefix: String,
}

pub trait TaskEncoder: Send + Sync {
  fn tasks(&self) -> &[EmbeddingTask];
  fn matryoshka_dimensions(&self) -> &[usize];
  fn forward_pooled_with_task(
    &self,
    input: &EncoderInput,
    pooling: Pooling,
    task: usize,
  ) -> Result<Tensor>;
}
