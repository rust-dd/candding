use candle_core::DType;
use candle_core::Module;
use candle_core::Tensor;
use candle_nn::Embedding;
use candle_nn::Linear;
use candle_nn::VarBuilder;
use candle_nn::embedding;
use candle_nn::linear;

use crate::error::Result;

#[derive(Clone, Copy)]
pub(super) struct LoraSpec {
  pub count: usize,
  pub rank: usize,
  pub scale: f64,
}

/// Both kinds add left @ right to the original weight. Jina stores these as B,A for projections and A,B for tables.
struct Factors {
  left: Tensor,
  right: Tensor,
  scale: f64,
}

impl Factors {
  fn load(
    vb: VarBuilder,
    rows: usize,
    cols: usize,
    spec: LoraSpec,
    (left, right): (&str, &str),
  ) -> Result<Self> {
    Ok(Self {
      left: vb.get((spec.count, rows, spec.rank), left)?,
      right: vb.get((spec.count, spec.rank, cols), right)?,
      scale: spec.scale,
    })
  }
}

pub(super) struct Projection {
  base: Linear,
  adapters: Option<Factors>,
}

impl Projection {
  pub fn load(input: usize, output: usize, vb: VarBuilder, spec: Option<LoraSpec>) -> Result<Self> {
    let Some(spec) = spec else {
      return Ok(Self {
        base: linear(input, output, vb)?,
        adapters: None,
      });
    };
    let weight = vb.pp("parametrizations.weight");
    Ok(Self {
      base: Linear::new(
        weight.get((output, input), "original")?,
        Some(vb.get(output, "bias")?),
      ),
      adapters: Some(Factors::load(
        weight.pp("0"),
        output,
        input,
        spec,
        ("lora_B", "lora_A"),
      )?),
    })
  }

  /// Each third of Wqkv has its own output rows and shares the input factor.
  pub fn rows(&self, start: usize, len: usize) -> Result<Self> {
    let weight = self.base.weight().narrow(0, start, len)?.contiguous()?;
    let bias = self
      .base
      .bias()
      .map(|b| b.narrow(0, start, len))
      .transpose()?;
    let adapters = self
      .adapters
      .as_ref()
      .map(|f| -> Result<_> {
        Ok(Factors {
          left: f.left.narrow(1, start, len)?,
          right: f.right.clone(),
          scale: f.scale,
        })
      })
      .transpose()?;
    Ok(Self {
      base: Linear::new(weight, bias),
      adapters,
    })
  }

  pub fn forward(&self, xs: &Tensor, task: Option<usize>) -> Result<Tensor> {
    let Some((factors, task)) = self.adapters.as_ref().zip(task) else {
      return Ok(self.base.forward(xs)?);
    };
    let left = factors.left.get(task)?;
    let right = factors.right.get(task)?;
    if xs.dtype() == DType::F32 {
      let low = Linear::new(right, None).forward(xs)?;
      let delta = Linear::new(left, None).forward(&low)?;
      return Ok((self.base.forward(xs)? + (delta * factors.scale)?)?);
    }
    // Upstream rounds the merged weight before projecting in half precision.
    let delta = (left.matmul(&right)? * factors.scale)?;
    let weight = (self.base.weight() + delta)?;
    Ok(Linear::new(weight, self.base.bias().cloned()).forward(xs)?)
  }
}

pub(super) struct TokenEmbedding {
  base: Embedding,
  adapters: Option<Factors>,
}

impl TokenEmbedding {
  pub fn load(rows: usize, hidden: usize, vb: VarBuilder, spec: Option<LoraSpec>) -> Result<Self> {
    let Some(spec) = spec else {
      return Ok(Self {
        base: embedding(rows, hidden, vb)?,
        adapters: None,
      });
    };
    let weight = vb.pp("parametrizations.weight");
    Ok(Self {
      base: Embedding::new(weight.get((rows, hidden), "original")?, hidden),
      adapters: Some(Factors::load(
        weight.pp("0"),
        rows,
        hidden,
        spec,
        ("lora_A", "lora_B"),
      )?),
    })
  }

  pub fn dtype(&self) -> DType {
    self.base.embeddings().dtype()
  }

  pub fn forward(&self, ids: &Tensor, task: Option<usize>) -> Result<Tensor> {
    let base = self.base.forward(ids)?;
    let Some((factors, task)) = self.adapters.as_ref().zip(task) else {
      return Ok(base);
    };
    // Gather first so an encode never materializes a second 250002 × 1024 vocabulary table.
    let left = factors
      .left
      .get(task)?
      .index_select(&ids.flatten_all()?, 0)?;
    let delta = (left.matmul(&factors.right.get(task)?)? * factors.scale)?;
    Ok((&base + delta.reshape(base.shape())?)?)
  }
}

#[cfg(test)]
mod tests;
