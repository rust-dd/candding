use std::fs;

use candle_core::DType;
use candle_core::Device;
use candle_nn::VarBuilder;

use super::ImageEmbedding;
use super::preprocess::ImageProcessor;
use super::tower::VisionTower;
use crate::CanddingError;
use crate::Family;
use crate::Result;
use crate::device;
use crate::embed::builder::canonical_source;
use crate::embed::builder::reject_unsupported_dtype;
use crate::embed::builder::resolve_dtype;
use crate::embed::fit;
use crate::hub::ModelSource;
use crate::hub::{self};
use crate::loader;
use crate::models::clip::ClipVisionModel;
use crate::models::jina_clip::JinaVisionModel;
use crate::registry;
use crate::weights;

pub struct ImageEmbeddingBuilder {
  spec: String,
  revision: String,
  device: Option<Device>,
  dtype: Option<DType>,
  batch_size: usize,
  normalize: bool,
}

impl ImageEmbeddingBuilder {
  pub(super) fn new(spec: String) -> Self {
    Self {
      spec,
      revision: "main".into(),
      device: None,
      dtype: None,
      batch_size: 8,
      normalize: true,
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

  pub fn revision(mut self, revision: impl Into<String>) -> Self {
    self.revision = revision.into();
    self
  }

  pub fn batch_size(mut self, batch_size: usize) -> Self {
    self.batch_size = batch_size.max(1);
    self
  }

  pub fn normalize(mut self, normalize: bool) -> Self {
    self.normalize = normalize;
    self
  }

  pub fn build(self) -> Result<ImageEmbedding> {
    let source = canonical_source(&self.spec, &self.revision);
    let descriptor = registry::dense::lookup(&self.spec);
    if matches!(source, ModelSource::Hub { .. })
      && (descriptor
        .as_ref()
        .is_some_and(|d| !matches!(d.family, Family::Clip | Family::JinaClip))
        || registry::other_catalog(&self.spec).is_some())
    {
      return Err(CanddingError::Image(format!(
        "{} has no image encoder",
        self.spec
      )));
    }
    let device = self.device.map_or_else(device::auto, Ok)?;
    let default_dtype = descriptor.as_ref().map_or(DType::F32, |d| d.default_dtype);
    let dtype = resolve_dtype(&self.spec, self.dtype, default_dtype, &device)?;
    if let Some(d) = descriptor {
      reject_unsupported_dtype(&self.spec, dtype, d.dtype_backends, &device)?;
      fit::check_download(
        &self.spec,
        &device,
        &source,
        d.size_gb,
        default_dtype,
        dtype,
      )?;
    }
    let dir = hub::resolve(&source, registry::weights_format(&self.spec))?;
    let config = loader::required(&dir, "config.json")?;
    let architecture = loader::read_architecture(&config)?;
    let load: fn(&str, VarBuilder) -> Result<VisionTower> = match architecture.as_str() {
      "clip" => |cfg, vb| ClipVisionModel::load(cfg, vb).map(VisionTower::Clip),
      "jina_clip" => |cfg, vb| JinaVisionModel::load(cfg, vb).map(VisionTower::Jina),
      _ => {
        return Err(CanddingError::Image(format!(
          "architecture {architecture} has no supported image encoder"
        )));
      }
    };
    let processor = ImageProcessor::load(&loader::required(&dir, "preprocessor_config.json")?)?;
    let files = loader::weight_files(&dir)?;
    fit::check_files(&self.spec, &device, &fit::at(&files, dtype))?;
    let vb = unsafe { weights::var_builder(&files, dtype, &device)? };
    let model = load(&fs::read_to_string(config)?, vb)?;
    if processor.crop_size() != model.image_size() {
      return Err(CanddingError::Image(format!(
        "processor crop size {} differs from model image size {}",
        processor.crop_size(),
        model.image_size()
      )));
    }
    Ok(ImageEmbedding {
      model,
      processor,
      device,
      dtype,
      batch_size: self.batch_size,
      normalize: self.normalize,
    })
  }
}
