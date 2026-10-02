//! Construction of a `TextEmbedding` from a model id or directory.

use std::fs;

use candle_core::DType;
use candle_core::Device;
use dtype::reject_unsupported_dtype;
pub(crate) use dtype::resolve_dtype;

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
use crate::registry::DtypeBackendSupport;
use crate::registry::Family;
use crate::registry::ModelDescriptor;
use crate::tokenizer::TextTokenizer;
use crate::tokenizer::read_pad_token;
use crate::weights;

mod dtype;

pub struct TextEmbeddingBuilder {
  spec: String,
  revision: String,
  device: Option<Device>,
  dtype: Option<DType>,
  max_length: Option<usize>,
  batch_size: usize,
  descriptor: Option<ModelDescriptor>,
  normalize: Option<bool>,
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
      normalize: None,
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

  /// Supplies the descriptor for a repository or local directory outside the registry, or overrides a dense
  /// entry's own. It does not make an id that only another catalog registers load here: `build` refuses that id
  /// with or without one.
  pub fn descriptor(mut self, descriptor: ModelDescriptor) -> Self {
    self.descriptor = Some(descriptor);
    self
  }

  /// Overrides the descriptor's `normalize` flag, `true` for every catalog model regardless of the repository's
  /// `modules.json`. The model-independent way to get the raw pooled vector back.
  pub fn normalize(mut self, normalize: bool) -> Self {
    self.normalize = Some(normalize);
    self
  }

  /// A hub id only the sparse, multi-vector or rerank catalog carries is refused before anything is fetched,
  /// whether or not a descriptor is supplied; a local directory is never refused this way, and an id no catalog
  /// carries still loads as an unregistered snapshot. A dtype the registered (or caller-supplied) descriptor's
  /// row refuses on the device is refused the same way, before anything is fetched. An unregistered snapshot has
  /// no row: the descriptor built from its files marks every dtype untested, so the only dtype refusal it meets
  /// is `resolve_dtype`'s refusal of an explicit CPU BF16 request, which also runs before the fetch.
  pub fn build(self) -> Result<TextEmbedding> {
    let source = canonical_source(&self.spec, &self.revision);
    refuse_another_catalogs_id(&self.spec, &source)?;
    let registered = self
      .descriptor
      .or_else(|| registry::dense::lookup(&self.spec));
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
      reject_unsupported_dtype(&self.spec, dtype, descriptor.dtype_backends, &device)?;
    }
    let dir = hub::resolve(&source, registry::weights_format(&self.spec))?;
    let files = loader::discover(&dir, loader::Pipeline::Dense)?;
    let config_json = fs::read_to_string(&files.config)?;
    let architecture = loader::read_architecture(&files.config)?;
    let family = Family::from_model_type(&architecture)
      .ok_or_else(|| CanddingError::UnsupportedArchitecture(architecture.clone()))?;
    tracing::info!(model = %self.spec, device = device::describe(&device), dtype = dtype.as_str(), "loading");
    let vb = unsafe { weights::var_builder(&files.weights, dtype, &device)? };
    let encoder = models::load_encoder(&architecture, &config_json, vb)?;
    let dense = files
      .dense_dirs
      .iter()
      .map(|dir| Dense::load(dir, &device))
      .collect::<Result<Vec<_>>>()?;
    let mut descriptor = match registered {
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
    if let Some(normalize) = self.normalize {
      descriptor.normalize = normalize;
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

/// `registry::other_catalog`'s answer for a hub id as the builder's refusal, naming the builder and command that
/// load the id. A local directory is a path rather than a registry id, whatever it is named, so it is not refused.
fn refuse_another_catalogs_id(spec: &str, source: &ModelSource) -> Result<()> {
  if let ModelSource::Local(_) = source {
    return Ok(());
  }
  match registry::other_catalog(spec) {
    Some(catalog) => Err(CanddingError::NonDenseModel {
      model: spec.to_string(),
      catalog: catalog.name().to_string(),
      entry_point: catalog.entry_point().to_string(),
    }),
    None => Ok(()),
  }
}

/// Where a spec is resolved from, under the registry's own spelling of any id it carries. The registry matches an
/// id case-insensitively and `cache::repo_dir_name` does not, so `baai/BGE-small-en-v1.5` would otherwise find its
/// entry and then fetch the repository into a second cache tree beside the one it already has. A local directory
/// is a path rather than a repository id and keeps the caller's spelling.
fn canonical_source(spec: &str, revision: &str) -> ModelSource {
  match ModelSource::parse(spec, revision) {
    ModelSource::Hub { repo_id, revision } => {
      let canonical = registry::canonical_id(&repo_id);
      ModelSource::Hub {
        repo_id: canonical.map_or(repo_id, str::to_string),
        revision,
      }
    }
    local => local,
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

/// Unregistered repositories follow their sentence-transformers files: pooling from 1_Pooling, normalization and
/// Dense modules from modules.json, the default length from sentence_bert_config.json.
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
  let max_seq_length = match &files.sentence_bert_config {
    Some(path) => loader::read_max_seq_length(path)?,
    None => None,
  };
  Ok(ModelDescriptor {
    id: id.to_string(),
    family,
    dim: dense
      .last()
      .map(Dense::out_features)
      .unwrap_or(encoder.hidden_size()),
    default_max_length: max_seq_length
      .unwrap_or(512)
      .min(encoder.max_position_embeddings()),
    pooling,
    normalize,
    query_template: None,
    passage_template: None,
    default_instruction: None,
    dense_dirs: dense_names(files),
    mrl: false,
    layer_norm_after_pooling: false,
    license: "unknown".to_string(),
    size_gb: 0.0,
    gated: false,
    phase: u8::MAX,
    backends: BackendSupport::untested(),
    default_dtype: DType::F32,
    dtype_backends: DtypeBackendSupport::untested(),
  })
}

#[cfg(test)]
mod tests;
