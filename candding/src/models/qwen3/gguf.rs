//! The official Q8_0 export uses the same split-half rotary layout as the original Qwen3 projections.

use std::path::Path;

use candle_core::DType;
use candle_core::Device;
use candle_core::Module;
use candle_core::Tensor;
use candle_core::quantized::GgmlDType;
use candle_core::quantized::QTensor;

use super::Qwen3Model;
use super::layer::Qwen3Layer;
use super::model::TokenEmbedding;
use crate::error::Result;
use crate::layers::rms_norm::RmsNorm;
use crate::models::Encoder;
use crate::tokenizer::TextTokenizer;
use crate::weights::gguf::Gguf;

mod config;

pub(crate) fn load(
  path: &Path,
  max_length: usize,
  device: &Device,
) -> Result<(Box<dyn Encoder>, TextTokenizer)> {
  let mut file = Gguf::open(path)?;
  let config = config::read(&file)?;
  let max_length = max_length.min(config.max_position_embeddings);
  let tokenizer = TextTokenizer::from_qwen3_gguf(&file, max_length)?;
  let embedding = file.tensor(
    "token_embd.weight",
    (config.vocab_size, config.hidden_size),
    GgmlDType::Q8_0,
    device,
  )?;
  let norm = file.tensor(
    "output_norm.weight",
    config.hidden_size,
    GgmlDType::F32,
    device,
  )?;
  let norm = RmsNorm::new(norm.dequantize(device)?, config.rms_norm_eps);
  let layers = (0..config.num_hidden_layers)
    .map(|index| {
      let mut weights = LayerWeights {
        file: &mut file,
        index,
        eps: config.rms_norm_eps,
        device,
      };
      Qwen3Layer::load_gguf(&config, &mut weights)
    })
    .collect::<Result<Vec<_>>>()?;
  let encoder = Qwen3Model::from_parts(config, embedding, layers, norm, DType::F32, device)?;
  Ok((Box::new(encoder), tokenizer))
}

impl TokenEmbedding for QTensor {
  fn lookup(&self, ids: &Tensor) -> candle_core::Result<Tensor> {
    self.embedding(ids)
  }

  fn dtype(&self) -> DType {
    DType::F32 // Candle dequantizes only the selected token rows into the activation dtype.
  }
}

pub(super) struct LayerWeights<'a> {
  file: &'a mut Gguf,
  index: usize,
  eps: f64,
  device: &'a Device,
}

impl LayerWeights<'_> {
  pub(super) fn projection(
    &mut self,
    name: &str,
    input: usize,
    output: usize,
  ) -> Result<Projection> {
    let name = format!("blk.{}.{name}.weight", self.index);
    Ok(Projection(self.file.tensor(
      &name,
      (output, input),
      GgmlDType::Q8_0,
      self.device,
    )?))
  }

  pub(super) fn norm(&mut self, name: &str, size: usize) -> Result<RmsNorm> {
    let name = format!("blk.{}.{name}.weight", self.index);
    let weight = self.file.tensor(&name, size, GgmlDType::F32, self.device)?;
    Ok(RmsNorm::new(weight.dequantize(self.device)?, self.eps))
  }
}

/// Feed all rows to Candle's quantized matmul as one contiguous matrix, for single texts and padded batches.
pub(super) struct Projection(QTensor);

impl Module for Projection {
  fn forward(&self, xs: &Tensor) -> candle_core::Result<Tensor> {
    let (batch, seq, hidden) = xs.dims3()?;
    let rows = xs.contiguous()?.reshape((batch * seq, hidden))?;
    rows.apply_op1_no_bwd(&self.0)?.reshape((batch, seq, ()))
  }
}

#[cfg(test)]
mod tests;
