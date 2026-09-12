//! Construction of a `TextEmbedding` from a model id or directory.

use std::fs;

use candle_core::DType;
use candle_core::Device;

use super::text::TextEmbedding;
use crate::device;
use crate::error::CanddingError;
use crate::error::Result;
use crate::hub;
use crate::hub::ModelSource;
use crate::layers::dense::Dense;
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
use crate::registry::Support;
use crate::tokenizer::TextTokenizer;
use crate::tokenizer::read_pad_token;
use crate::weights;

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
    let registered = self.descriptor.or_else(|| registry::lookup(&self.spec));
    let dir = hub::resolve(&source, registry::weights_format(&self.spec))?;
    let files = loader::discover(&dir)?;
    let config_json = fs::read_to_string(&files.config)?;
    let architecture = loader::read_architecture(&files.config)?;
    let family = Family::from_model_type(&architecture)
      .ok_or_else(|| CanddingError::UnsupportedArchitecture(architecture.clone()))?;
    let device = match self.device {
      Some(device) => device,
      None => device::auto()?,
    };
    let default_dtype = registered
      .as_ref()
      .map(|d| d.default_dtype)
      .unwrap_or(DType::F32);
    let dtype = resolve_dtype(&self.spec, self.dtype, default_dtype, &device)?;
    if let Some(descriptor) = registered.as_ref() {
      reject_unsupported_dtype(&self.spec, dtype, descriptor.dtypes, &device)?;
    }
    tracing::info!(model = %self.spec, device = device::describe(&device), dtype = dtype.as_str(), "loading");
    let vb = unsafe { weights::var_builder(&files.weights, dtype, &device)? };
    let encoder = models::load_encoder(&architecture, &config_json, vb)?;
    let dense = files
      .dense_dirs
      .iter()
      .map(|dir| Dense::load(dir, &device))
      .collect::<Result<Vec<_>>>()?;
    let descriptor = match registered {
      Some(descriptor) => descriptor,
      None => descriptor_from_snapshot(&self.spec, family, &files, encoder.as_ref(), &dense)?,
    };
    let found = dense_names(&files);
    if descriptor.dense_dirs != found {
      return Err(CanddingError::DenseMismatch {
        expected: descriptor.dense_dirs.clone(),
        found,
      });
    }
    let max_length = self
      .max_length
      .unwrap_or(descriptor.default_max_length)
      .min(encoder.max_position_embeddings());
    let pad = read_pad_token(&config_json, files.tokenizer_config.as_deref())?;
    let tokenizer = TextTokenizer::from_file(&files.tokenizer, max_length, pad)?;
    Ok(TextEmbedding::new(
      encoder,
      tokenizer,
      dense,
      descriptor,
      device,
      dtype,
      self.batch_size,
    ))
  }
}

/// The directory names (`2_Dense`, `3_Dense`) the loader found, for the descriptor check and snapshot descriptors.
fn dense_names(files: &ModelFiles) -> Vec<String> {
  files
    .dense_dirs
    .iter()
    .filter_map(|p| p.file_name())
    .map(|n| n.to_string_lossy().into_owned())
    .collect()
}

/// A catalog entry marks a dtype `Unsupported` when the model's own numbers do not survive it, as EmbeddingGemma's
/// residual stream does not survive f16. Loading it anyway would hand back NaN vectors instead of an error.
///
/// The second refusal is the same hazard on one device only, which `DtypeSupport` cannot express because it is per
/// dtype while `Support` is per device. candle's CPU f16 matmul accumulates in f16 where the Metal path does not,
/// and two jina-embeddings-v2 checkpoints return NaN under it while passing on the accelerator; marking f16
/// `Unsupported` for them would refuse the runs that work. `base-zh` is the reason this refuses rather than warns:
/// it returns NaN for some inputs and correct vectors for others, so a caller's smoke test proves nothing.
pub(crate) fn reject_unsupported_dtype(
  model: &str,
  dtype: DType,
  dtypes: DtypeSupport,
  device: &Device,
) -> Result<()> {
  if dtypes.status(dtype) == Support::Unsupported {
    return Err(CanddingError::UnsupportedDtype {
      model: model.to_string(),
      dtype: dtype.as_str().to_string(),
    });
  }
  if device.is_cpu() && registry::dtype_needs_accelerator(model, dtype) {
    return Err(CanddingError::UnsupportedOnDevice {
      model: model.to_string(),
      device: "cpu".to_string(),
      op: format!(
        "{} matmul for this checkpoint (it returns NaN there)",
        dtype.as_str()
      ),
    });
  }
  Ok(())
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
    tracing::warn!(
      model,
      "f16 on cpu runs through candle's software f16 matmul, which accumulates in f16: slow and less precise than f32"
    );
  }
  Ok(dtype)
}

/// Unregistered repositories follow their sentence-transformers files: pooling from 1_Pooling, normalization and Dense modules from modules.json.
fn descriptor_from_snapshot(
  id: &str,
  family: Family,
  files: &ModelFiles,
  encoder: &dyn Encoder,
  dense: &[Dense],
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
    dim: dense
      .last()
      .map(Dense::out_features)
      .unwrap_or(encoder.hidden_size()),
    default_max_length: encoder.max_position_embeddings().min(512),
    pooling,
    normalize,
    query_template: None,
    passage_template: None,
    default_instruction: None,
    dense_dirs: dense_names(files),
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
  use candle_core::Device;

  use super::*;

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
  fn a_dtype_the_catalog_marks_unsupported_is_rejected() {
    let dtypes = DtypeSupport {
      f32: Support::Verified,
      f16: Support::Unsupported,
      bf16: Support::Verified,
    };
    let err = reject_unsupported_dtype("m", DType::F16, dtypes, &Device::Cpu).unwrap_err();
    assert!(
      matches!(err, CanddingError::UnsupportedDtype { .. }),
      "{err}"
    );
    assert!(err.to_string().contains("f16"), "{err}");
    assert!(reject_unsupported_dtype("m", DType::BF16, dtypes, &Device::Cpu).is_ok());
  }

  /// The two jina-embeddings-v2 checkpoints whose f16 returns NaN on candle's CPU matmul are refused there and
  /// allowed everywhere else, which is the combination `DtypeSupport` cannot express: their f16 is `Verified` on
  /// the accelerator's evidence, so the flat status says yes and only the device makes it wrong. An id the
  /// registry does not carry has no entry to consult and is unaffected.
  #[test]
  fn an_accelerator_only_dtype_is_refused_on_the_cpu_and_nowhere_else() {
    let dtypes = DtypeSupport::verified();
    for id in [
      "jinaai/jina-embeddings-v2-base-de",
      "jinaai/jina-embeddings-v2-base-zh",
    ] {
      let err = reject_unsupported_dtype(id, DType::F16, dtypes, &Device::Cpu).unwrap_err();
      assert!(
        matches!(err, CanddingError::UnsupportedOnDevice { .. }),
        "{err}"
      );
      assert!(err.to_string().contains("NaN"), "{err}");
      assert!(
        reject_unsupported_dtype(id, DType::F32, dtypes, &Device::Cpu).is_ok(),
        "only f16 is refused"
      );
    }
    for id in [
      "jinaai/jina-embeddings-v2-base-es",
      "jinaai/jina-embeddings-v2-small-en",
      "an-id-the-registry-does-not-carry",
    ] {
      assert!(
        reject_unsupported_dtype(id, DType::F16, dtypes, &Device::Cpu).is_ok(),
        "{id} computes f16 on the cpu"
      );
    }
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
