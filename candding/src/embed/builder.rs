//! Construction of a `TextEmbedding` from a model id or directory.

use std::fs;
use std::path::Path;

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
use crate::tokenizer::PadToken;
use crate::tokenizer::TextTokenizer;

pub struct TextEmbeddingBuilder {
  spec: String,
  revision: String,
  device: Option<Device>,
  dtype: Option<DType>,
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
      dtype: None,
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
    self.dtype = Some(dtype);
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
    let registered = self.descriptor.or_else(|| registry::lookup(&self.spec));
    let default_dtype = registered
      .as_ref()
      .map(|d| d.default_dtype)
      .unwrap_or(DType::F32);
    let dtype = resolve_dtype(&self.spec, self.dtype, default_dtype, &device)?;
    tracing::info!(model = %self.spec, device = device::describe(&device), dtype = dtype.as_str(), "loading");
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&files.weights, dtype, &device)? };
    let encoder = models::load_encoder(&model_type, &config_json, vb)?;
    let descriptor = match registered {
      Some(descriptor) => descriptor,
      None => descriptor_from_snapshot(&self.spec, family, &files, encoder.as_ref())?,
    };
    let max_length = self
      .max_length
      .unwrap_or(descriptor.default_max_length)
      .min(encoder.max_position_embeddings());
    let pad = read_pad_token(&config_json, files.tokenizer_config.as_deref())?;
    let tokenizer = TextTokenizer::from_file(&files.tokenizer, max_length, pad)?;
    Ok(TextEmbedding::new(
      encoder,
      tokenizer,
      descriptor,
      device,
      dtype,
      self.batch_size,
    ))
  }
}

/// BF16 has no CPU matmul in candle: an explicit request fails, a descriptor default falls back to F32.
pub(crate) fn resolve_dtype(
  model: &str,
  requested: Option<DType>,
  default: DType,
  device: &Device,
) -> Result<DType> {
  let dtype = match requested {
    Some(DType::BF16) if device.is_cpu() => {
      return Err(CanddingError::UnsupportedOnDevice {
        model: model.to_string(),
        device: "cpu".to_string(),
        op: "bf16 matmul".to_string(),
      });
    }
    Some(dtype) => dtype,
    None if default == DType::BF16 && device.is_cpu() => {
      tracing::warn!(
        model,
        "default dtype bf16 has no cpu matmul in candle; loading f32 instead"
      );
      DType::F32
    }
    None => default,
  };
  if dtype == DType::F16 && device.is_cpu() {
    tracing::info!(
      model,
      "f16 on cpu runs through a software matmul and is slow"
    );
  }
  Ok(dtype)
}

#[derive(Deserialize)]
struct PadConfig {
  #[serde(default)]
  pad_token_id: Option<u32>,
}

#[derive(Deserialize)]
struct TokenizerConfig {
  #[serde(default)]
  pad_token: Option<PadTokenField>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum PadTokenField {
  Plain(String),
  Added { content: String },
}

fn read_pad_token(config_json: &str, tokenizer_config: Option<&Path>) -> Result<PadToken> {
  let cfg: PadConfig = serde_json::from_str(config_json)?;
  if let Some(id) = cfg.pad_token_id {
    return Ok(PadToken::Id(id));
  }
  if let Some(path) = tokenizer_config {
    let tc: TokenizerConfig = serde_json::from_str(&fs::read_to_string(path)?)?;
    if let Some(field) = tc.pad_token {
      return Ok(PadToken::Named(match field {
        PadTokenField::Plain(name) => name,
        PadTokenField::Added { content } => content,
      }));
    }
  }
  Ok(PadToken::Unknown)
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
  use std::fs;

  use candle_core::Device;
  use tempfile::tempdir;

  use super::*;
  use crate::tokenizer::PadToken;

  #[test]
  fn pad_token_prefers_config_then_tokenizer_config_then_unknown() {
    let dir = tempdir().unwrap();
    let plain = dir.path().join("plain.json");
    fs::write(&plain, r#"{"pad_token": "<|endoftext|>"}"#).unwrap();
    let added = dir.path().join("added.json");
    fs::write(
      &added,
      r#"{"pad_token": {"content": "<pad>", "lstrip": false}}"#,
    )
    .unwrap();
    assert!(matches!(
      read_pad_token(r#"{"pad_token_id": 1}"#, Some(plain.as_path())).unwrap(),
      PadToken::Id(1)
    ));
    assert!(matches!(
      read_pad_token(r#"{"pad_token_id": null}"#, Some(plain.as_path())).unwrap(),
      PadToken::Named(name) if name == "<|endoftext|>"
    ));
    assert!(matches!(
      read_pad_token("{}", Some(added.as_path())).unwrap(),
      PadToken::Named(name) if name == "<pad>"
    ));
    assert!(matches!(
      read_pad_token("{}", None).unwrap(),
      PadToken::Unknown
    ));
  }

  #[test]
  fn explicit_bf16_on_cpu_is_rejected() {
    assert!(matches!(
      resolve_dtype("m", Some(DType::BF16), DType::F32, &Device::Cpu),
      Err(CanddingError::UnsupportedOnDevice { .. })
    ));
  }

  #[test]
  fn default_bf16_on_cpu_falls_back_to_f32() {
    assert_eq!(
      resolve_dtype("m", None, DType::BF16, &Device::Cpu).unwrap(),
      DType::F32
    );
  }

  #[test]
  fn other_dtypes_resolve_as_given() {
    assert_eq!(
      resolve_dtype("m", Some(DType::F16), DType::F32, &Device::Cpu).unwrap(),
      DType::F16
    );
    assert_eq!(
      resolve_dtype("m", None, DType::F32, &Device::Cpu).unwrap(),
      DType::F32
    );
  }
}
