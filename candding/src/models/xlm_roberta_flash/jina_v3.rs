use std::collections::BTreeMap;
use std::collections::BTreeSet;

use candle_core::DType;
use candle_core::Tensor;
use candle_nn::VarBuilder;
use serde::Deserialize;

use super::PositionScheme;
use super::XlmRobertaFlashConfig;
use super::XlmRobertaFlashModel;
use super::lora::LoraSpec;
use crate::CanddingError;
use crate::Pooling;
use crate::Result;
use crate::models::EmbeddingTask;
use crate::models::Encoder;
use crate::models::EncoderInput;
use crate::models::TaskEncoder;
use crate::models::tasks::PASSAGE_TASK;
use crate::models::tasks::QUERY_TASK;

const TASKS: [&str; 5] = [
  QUERY_TASK,
  PASSAGE_TASK,
  "separation",
  "classification",
  "text-matching",
];
pub(crate) const DEFAULT_MAX_LENGTH: usize = 8192;

#[derive(Deserialize)]
struct AdapterConfig {
  lora_adaptations: Vec<String>,
  lora_rank: usize,
  lora_alpha: f64,
  task_instructions: BTreeMap<String, String>,
  matryoshka_dimensions: Vec<usize>,
  #[serde(default)]
  truncate_dim: Option<usize>,
  #[serde(default)]
  emb_pooler: Option<String>,
}

impl AdapterConfig {
  fn validate(&self, base: &XlmRobertaFlashConfig) -> Result<()> {
    let unsupported =
      |feature: &str| CanddingError::UnsupportedArchitecture(format!("Jina v3 with {feature}"));
    if !base.load_trained_adapters || self.lora_rank == 0 || !self.lora_alpha.is_finite() {
      return Err(unsupported(
        "missing trained LoRA adapters, invalid rank or invalid alpha",
      ));
    }
    let tasks: BTreeSet<_> = self.lora_adaptations.iter().map(String::as_str).collect();
    if self.lora_adaptations.len() != TASKS.len()
      || tasks != BTreeSet::from(TASKS)
      || tasks != self.task_instructions.keys().map(String::as_str).collect()
    {
      return Err(unsupported(
        "inconsistent lora_adaptations and task_instructions",
      ));
    }
    if base.num_attention_heads == 0
      || base.hidden_size == 0
      || !base.hidden_size.is_multiple_of(base.num_attention_heads)
      || !base.head_dim().is_multiple_of(2)
    {
      return Err(unsupported("invalid rotary attention head dimensions"));
    }
    let dims: BTreeSet<_> = self.matryoshka_dimensions.iter().copied().collect();
    if dims.len() != self.matryoshka_dimensions.len()
      || dims.contains(&0)
      || dims.last() != Some(&base.hidden_size)
    {
      return Err(unsupported("invalid matryoshka_dimensions"));
    }
    if self.truncate_dim.is_some() || !matches!(self.emb_pooler.as_deref(), None | Some("mean")) {
      return Err(unsupported(
        "a default truncate_dim or a non-mean emb_pooler",
      ));
    }
    Ok(())
  }
}

/// The task names in config order index the leading axis of every LoRA tensor in the checkpoint.
pub struct JinaV3Model {
  backbone: XlmRobertaFlashModel,
  tasks: Vec<EmbeddingTask>,
  dimensions: Vec<usize>,
}

impl JinaV3Model {
  pub fn load(config_json: &str, vb: VarBuilder) -> Result<Self> {
    let base: XlmRobertaFlashConfig = serde_json::from_str(config_json)?;
    let mut adapters: AdapterConfig = serde_json::from_str(config_json)?;
    adapters.validate(&base)?;
    let scheme = PositionScheme::resolve(
      Some(PositionScheme::Rotary),
      base.position_embedding_type.as_deref(),
    )?;
    let spec = LoraSpec {
      count: adapters.lora_adaptations.len(),
      rank: adapters.lora_rank,
      scale: adapters.lora_alpha / adapters.lora_rank as f64,
    };
    let backbone = XlmRobertaFlashModel::load_blocks(base, vb, scheme, Some(spec))?;
    let tasks = adapters
      .lora_adaptations
      .into_iter()
      .map(|name| EmbeddingTask {
        prefix: adapters
          .task_instructions
          .remove(&name)
          .expect("validated task instruction"),
        name,
      })
      .collect();
    Ok(Self {
      backbone,
      tasks,
      dimensions: adapters.matryoshka_dimensions,
    })
  }

  /// Jina's encode casts every token to F32 before the masked reduction, including a half-precision forward.
  fn pool(&self, input: &EncoderInput, pooling: Pooling, task: Option<usize>) -> Result<Tensor> {
    let hidden = self
      .backbone
      .forward_adapted(input, task)?
      .to_dtype(DType::F32)?;
    crate::pooling::pool(pooling, &hidden, input.attention_mask, input.lengths)
  }
}

impl Encoder for JinaV3Model {
  fn forward(&self, input: &EncoderInput) -> Result<Tensor> {
    self.backbone.forward(input)
  }

  fn forward_pooled(&self, input: &EncoderInput, pooling: Pooling) -> Result<Tensor> {
    self.pool(input, pooling, None)
  }

  fn task_encoder(&self) -> Option<&dyn TaskEncoder> {
    Some(self)
  }

  fn hidden_size(&self) -> usize {
    self.backbone.hidden_size()
  }

  fn max_position_embeddings(&self) -> usize {
    self.backbone.max_position_embeddings()
  }

  fn weights_dtype(&self) -> DType {
    self.backbone.weights_dtype()
  }
}

impl TaskEncoder for JinaV3Model {
  fn tasks(&self) -> &[EmbeddingTask] {
    &self.tasks
  }

  fn matryoshka_dimensions(&self) -> &[usize] {
    &self.dimensions
  }

  fn forward_pooled_with_task(
    &self,
    input: &EncoderInput,
    pooling: Pooling,
    task: usize,
  ) -> Result<Tensor> {
    self.pool(input, pooling, Some(task))
  }
}

#[cfg(test)]
mod tests;
