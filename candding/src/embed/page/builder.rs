use std::fs;

use candle_core::DType;
use candle_core::Device;

use super::MultiVectorImageEmbedding;
use super::precision;
use super::tokens::PageTokens;
use crate::CanddingError;
use crate::Result;
use crate::device;
use crate::embed::builder::canonical_source;
use crate::embed::builder::reject_unsupported_dtype;
use crate::embed::builder::resolve_weight_dtype;
use crate::embed::fit;
use crate::embed::image::ImageProcessor;
use crate::hub;
use crate::hub::ModelSource;
use crate::loader;
use crate::models::MultiVectorHead;
use crate::models::colpali::ColPaliModel;
use crate::registry::Backend;
use crate::registry::multi_vector;
use crate::weights;

pub struct MultiVectorImageEmbeddingBuilder {
  spec: String,
  revision: String,
  device: Option<Device>,
  dtype: Option<DType>,
  max_length: Option<usize>,
  batch_size: usize,
}

impl MultiVectorImageEmbeddingBuilder {
  pub(super) fn new(spec: String) -> Self {
    Self {
      spec,
      revision: "main".into(),
      device: None,
      dtype: None,
      max_length: None,
      batch_size: 1,
    }
  }

  pub fn revision(mut self, revision: impl Into<String>) -> Self {
    self.revision = revision.into();
    self
  }

  pub fn device(mut self, device: Device) -> Self {
    self.device = Some(device);
    self
  }

  pub fn dtype(mut self, dtype: DType) -> Self {
    self.dtype = Some(dtype);
    self
  }

  pub fn max_length(mut self, max_length: usize) -> Self {
    self.max_length = Some(max_length);
    self
  }

  pub fn batch_size(mut self, batch_size: usize) -> Self {
    self.batch_size = batch_size.max(1);
    self
  }

  pub fn build(self) -> Result<MultiVectorImageEmbedding> {
    let source = canonical_source(&self.spec, &self.revision);
    let registered = multi_vector::lookup(&self.spec);
    if matches!(source, ModelSource::Hub { .. })
      && !registered
        .as_ref()
        .is_some_and(|d| d.head == MultiVectorHead::ColPali)
    {
      return Err(CanddingError::Image(format!(
        "{} has no registered page embedding head",
        self.spec
      )));
    }
    let device = self.device.map_or_else(device::auto, Ok)?;
    let default_dtype = registered.as_ref().map_or(DType::F16, |d| d.default_dtype);
    let dtype = resolve_weight_dtype(&self.spec, self.dtype, default_dtype, &device)?;
    let compute = ColPaliModel::compute_dtype_for(Backend::of(&device), dtype);
    if let Some(d) = &registered {
      reject_unsupported_dtype(&self.spec, dtype, d.dtype_backends, &device)?;
      let size_gb = if compute == dtype {
        d.size_gb
      } else {
        d.size_gb + precision::MIXED_EXTRA_GB
      };
      fit::check_download(&self.spec, &device, &source, size_gb, DType::BF16, dtype)?;
    }
    let dir = hub::resolve(&source, crate::WeightsFormat::Safetensors)?;
    let config = loader::required(&dir, "config.json")?;
    if loader::read_architecture(&config)? != "colpali" {
      return Err(CanddingError::Image(format!(
        "{} does not declare the ColPali architecture",
        self.spec
      )));
    }
    if registered.is_none() {
      reject_unsupported_dtype(
        &self.spec,
        dtype,
        multi_vector::colpali_v13().dtype_backends,
        &device,
      )?;
    }
    let processor = ImageProcessor::load(&loader::required(&dir, "preprocessor_config.json")?)?;
    let files = loader::weight_files(&dir)?;
    precision::check_files(&self.spec, &device, &files, dtype, compute)?;
    let vb = unsafe { weights::var_builder(&files, dtype, &device)? };
    let model = ColPaliModel::load_with_compute_dtype(&fs::read_to_string(config)?, vb, compute)?;
    if processor.crop_size() != model.image_size() {
      return Err(CanddingError::Image(format!(
        "processor size {} differs from ColPali image size {}",
        processor.crop_size(),
        model.image_size()
      )));
    }
    let mut descriptor = registered.unwrap_or_else(|| {
      crate::MultiVectorDescriptor::new(
        &self.spec,
        crate::Family::ColPali,
        MultiVectorHead::ColPali,
        model.hidden_size(),
        model.dim(),
      )
    });
    descriptor.default_max_length = model.max_position_embeddings();
    let max_length = self
      .max_length
      .unwrap_or(descriptor.default_max_length)
      .min(model.max_position_embeddings());
    let tokens = PageTokens::load(
      &loader::required(&dir, "tokenizer.json")?,
      model.image_seq_len(),
      model.image_token_id(),
      model.max_position_embeddings(),
      max_length,
    )?;
    Ok(MultiVectorImageEmbedding {
      model,
      processor,
      tokens,
      descriptor,
      device,
      dtype,
      batch_size: self.batch_size,
      max_length,
    })
  }
}
