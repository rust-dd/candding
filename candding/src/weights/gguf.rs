//! GGUF stores its architecture, tokenizer and per-tensor quantization alongside the weights.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use candle_core::Device;
use candle_core::Result;
use candle_core::Shape;
use candle_core::quantized::GgmlDType;
use candle_core::quantized::QTensor;
use candle_core::quantized::gguf_file::Content;
use candle_core::quantized::gguf_file::Value;

pub(crate) struct Gguf {
  content: Content,
  file: BufReader<File>,
}

impl Gguf {
  pub(crate) fn open(path: &Path) -> Result<Self> {
    let mut file = BufReader::new(File::open(path)?);
    let content = Content::read(&mut file)?;
    Ok(Self { content, file })
  }

  pub(crate) fn value(&self, key: &str) -> Result<&Value> {
    self
      .content
      .metadata
      .get(key)
      .ok_or_else(|| candle_core::Error::Msg(format!("missing GGUF metadata `{key}`")))
  }

  pub(crate) fn tensor(
    &mut self,
    name: &str,
    shape: impl Into<Shape>,
    dtype: GgmlDType,
    device: &Device,
  ) -> Result<QTensor> {
    let info = self
      .content
      .tensor_infos
      .get(name)
      .ok_or_else(|| candle_core::Error::Msg(format!("missing GGUF tensor `{name}`")))?;
    let shape = shape.into();
    if info.shape != shape || info.ggml_dtype != dtype {
      candle_core::bail!(
        "GGUF tensor `{name}` is {:?} {:?}, expected {dtype:?} {shape:?}",
        info.ggml_dtype,
        info.shape
      )
    }
    info.read(&mut self.file, self.content.tensor_data_offset, device)
  }
}
