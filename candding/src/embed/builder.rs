//! Construction of a `TextEmbedding` from a model id or directory.

use std::fs;

use candle_core::DType;
use candle_core::Device;
use candle_nn::VarBuilder;
use serde::Deserialize;

use super::text::TextEmbedding;
use crate::device;
use crate::error::CanddingError;
use crate::error::Result;
use crate::hub;
use crate::hub::ModelSource;
use crate::loader;
use crate::loader::ModelFiles;
use crate::models;
use crate::models::Encoder;
use crate::pooling::Pooling;
use crate::registry;
use crate::registry::BackendSupport;
use crate::registry::DtypeSupport;
use crate::registry::Family;
use crate::registry::ModelDescriptor;
use crate::tokenizer::TextTokenizer;

pub struct TextEmbeddingBuilder {
  spec: String,
  revision: String,
  device: Option<Device>,
  dtype: DType,
  max_length: Option<usize>,
  batch_size: usize,
  descriptor: Option<ModelDescriptor>,
}

impl TextEmbeddingBuilder {
  pub(crate) fn new(spec: impl Into<String>) -> Self {
    Self {
      spec: spec.into(),
      revision: "main".to_string(),
      device: None,
      dtype: DType::F32,
      max_length: None,
      batch_size: 32,
      descriptor: None,
    }
  }

  pub fn device(mut self, device: Device) -> Self {
    self.device = Some(device);
    self
  }

  pub fn dtype(mut self, dtype: DType) -> Self {
    self.dtype = dtype;
    self
  }

  /// Capped at the model's `max_position_embeddings` when building.
  pub fn max_length(mut self, max_length: usize) -> Self {
    self.max_length = Some(max_length);
    self
  }

  pub fn batch_size(mut self, batch_size: usize) -> Self {
    self.batch_size = batch_size.max(1);
    self
  }

  pub fn revision(mut self, revision: impl Into<String>) -> Self {
    self.revision = revision.into();
    self
  }

  /// Supplies or overrides the descriptor, for repositories outside the registry.
  pub fn descriptor(mut self, descriptor: ModelDescriptor) -> Self {
    self.descriptor = Some(descriptor);
    self
  }

  pub fn build(self) -> Result<TextEmbedding> {
    let source = ModelSource::parse(&self.spec, &self.revision);
    let dir = hub::resolve(&source)?;
    let files = loader::discover(&dir)?;
    let config_json = fs::read_to_string(&files.config)?;
    let model_type = loader::read_model_type(&files.config)?;
    let family = Family::from_model_type(&model_type)
      .ok_or_else(|| CanddingError::UnsupportedArchitecture(model_type.clone()))?;
    let device = match self.device {
      Some(device) => device,
      None => device::auto()?,
    };
    tracing::info!(model = %self.spec, device = device::describe(&device), dtype = ?self.dtype, "loading");
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&files.weights, self.dtype, &device)? };
    let encoder = models::load_encoder(&model_type, &config_json, vb)?;
    let descriptor = match self.descriptor.or_else(|| registry::lookup(&self.spec)) {
      Some(descriptor) => descriptor,
      None => descriptor_from_snapshot(&self.spec, family, &files, encoder.as_ref())?,
    };
    let max_length = self
      .max_length
      .unwrap_or(descriptor.default_max_length)
      .min(encoder.max_position_embeddings());
    let tokenizer =
      TextTokenizer::from_file(&files.tokenizer, max_length, read_pad_id(&config_json)?)?;
    Ok(TextEmbedding::new(
      encoder,
      tokenizer,
      descriptor,
      device,
      self.dtype,
      self.batch_size,
    ))
  }
}

#[derive(Deserialize)]
struct PadConfig {
  #[serde(default)]
  pad_token_id: Option<u32>,
}

fn read_pad_id(config_json: &str) -> Result<u32> {
  let cfg: PadConfig = serde_json::from_str(config_json)?;
  Ok(cfg.pad_token_id.unwrap_or(0))
}

/// Unregistered repositories follow their sentence-transformers files: pooling from `1_Pooling`, normalization from `modules.json`.
fn descriptor_from_snapshot(
  id: &str,
  family: Family,
  files: &ModelFiles,
  encoder: &dyn Encoder,
) -> Result<ModelDescriptor> {
  let pooling = match &files.pooling_config {
    Some(path) => loader::read_pooling(path)?,
    None => Pooling::Mean,
  };
  let normalize = match &files.modules {
    Some(path) => loader::has_normalize(&loader::read_modules(path)?),
    None => false,
  };
  Ok(ModelDescriptor {
    id: id.to_string(),
    family,
    dim: encoder.hidden_size(),
    default_max_length: encoder.max_position_embeddings().min(512),
    pooling,
    normalize,
    query_template: None,
    passage_template: None,
    default_instruction: None,
    dense_dirs: Vec::new(),
    mrl: false,
    license: "unknown".to_string(),
    size_gb: 0.0,
    gated: false,
    phase: u8::MAX,
    backends: BackendSupport::untested(),
    default_dtype: DType::F32,
    dtypes: DtypeSupport::untested(),
  })
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn pad_id_defaults_to_zero_when_null_or_absent() {
    assert_eq!(read_pad_id(r#"{"pad_token_id": null}"#).unwrap(), 0);
    assert_eq!(read_pad_id("{}").unwrap(), 0);
    assert_eq!(read_pad_id(r#"{"pad_token_id": 1}"#).unwrap(), 1);
  }
}
