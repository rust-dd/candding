use candle_core::DType;
use candle_core::Module;
use candle_core::Tensor;
use candle_nn::Embedding;
use candle_nn::Linear;
use candle_nn::VarBuilder;
use candle_nn::embedding;

use super::attention::GemmaAttention;
use super::config::TextConfig;
use crate::Result;
use crate::layers::activation::Activation;
use crate::layers::mask::AttentionMask;
use crate::layers::mlp::GatedMlp;
use crate::layers::rms_norm::RmsNorm;
use crate::layers::rms_norm::RmsNormStyle;
use crate::layers::rope::RotaryEmbedding;
use crate::models::EncoderInput;

// The wider matrix lives only for this GEMM. The checkpoint retains the storage dtype.
pub(super) fn project(layer: &Linear, xs: &Tensor) -> candle_core::Result<Tensor> {
  let dtype = xs.dtype();
  if layer.weight().dtype() == dtype {
    return layer.forward(xs);
  }
  let weight = layer.weight().to_dtype(dtype)?;
  let bias = layer.bias().map(|b| b.to_dtype(dtype)).transpose()?;
  // A VarMap can track gradients. Detaching the result releases the temporary matrix there too.
  Ok(Linear::new(weight, bias).forward(xs)?.detach())
}

enum GemmaNorm {
  PrecomputedScale(RmsNorm),
  StoredOffset { weight: Tensor, eps: f32 },
}

impl GemmaNorm {
  fn load(config: &TextConfig, vb: VarBuilder, compute_dtype: DType) -> Result<Self> {
    if vb.dtype() != compute_dtype {
      return Ok(Self::StoredOffset {
        weight: vb.get_with_hints(config.hidden_size, "weight", candle_nn::Init::Const(1.0))?,
        eps: config.rms_norm_eps as f32,
      });
    }
    Ok(Self::PrecomputedScale(RmsNorm::load(
      vb.set_dtype(DType::F32),
      config.hidden_size,
      config.rms_norm_eps,
      RmsNormStyle::OnePlusScale,
    )?))
  }

  // Gemma applies (1 + weight) in F32, along with the variance, before casting the result back.
  fn forward(&self, x: &Tensor) -> Result<Tensor> {
    let xs = x.to_dtype(DType::F32)?;
    let output = match self {
      Self::PrecomputedScale(norm) => norm.forward(&xs)?,
      Self::StoredOffset { weight, eps } => {
        let scale = (weight.to_dtype(DType::F32)? + 1.0)?;
        candle_nn::ops::rms_norm(&xs.contiguous()?, &scale, *eps)?
      }
    };
    Ok(output.to_dtype(x.dtype())?)
  }
}

struct GemmaLayer {
  norm_attn: GemmaNorm,
  attn: GemmaAttention,
  norm_mlp: GemmaNorm,
  mlp: GatedMlp,
}

impl GemmaLayer {
  fn load(config: &TextConfig, vb: VarBuilder, compute_dtype: DType) -> Result<Self> {
    Ok(Self {
      norm_attn: GemmaNorm::load(config, vb.pp("input_layernorm"), compute_dtype)?,
      attn: GemmaAttention::load(config, vb.pp("self_attn"))?,
      norm_mlp: GemmaNorm::load(config, vb.pp("post_attention_layernorm"), compute_dtype)?,
      mlp: GatedMlp::load(
        vb.pp("mlp"),
        config.hidden_size,
        config.intermediate_size,
        config
          .hidden_activation
          .unwrap_or(Activation::GeluPytorchTanh),
      )?,
    })
  }

  fn forward(
    &self,
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    mask: &AttentionMask,
  ) -> Result<Tensor> {
    let attended = self
      .attn
      .forward(&self.norm_attn.forward(x)?, cos, sin, mask)?;
    let hidden = (x + attended)?;
    let output = self
      .mlp
      .forward_with(&self.norm_mlp.forward(&hidden)?, project)?;
    Ok((hidden + output)?)
  }
}

pub(super) struct Gemma {
  pub embeddings: Embedding,
  scale: Tensor,
  layers: Vec<GemmaLayer>,
  norm: GemmaNorm,
  rope: RotaryEmbedding,
  heads: usize,
  head_dim: usize,
  pub max_positions: usize,
}

impl Gemma {
  pub fn load(config: &TextConfig, vb: VarBuilder, compute_dtype: DType) -> Result<Self> {
    let layers = (0..config.num_hidden_layers)
      .map(|i| GemmaLayer::load(config, vb.pp(format!("layers.{i}")), compute_dtype))
      .collect::<Result<Vec<_>>>()?;
    Ok(Self {
      embeddings: embedding(config.vocab_size, config.hidden_size, vb.pp("embed_tokens"))?,
      scale: Tensor::new((config.hidden_size as f64).sqrt() as f32, vb.device())?
        .to_dtype(compute_dtype)?,
      norm: GemmaNorm::load(config, vb.pp("norm"), compute_dtype)?,
      rope: RotaryEmbedding::new(
        config.head_dim,
        config.max_position_embeddings + 1,
        config.rope_theta,
        compute_dtype,
        vb.device(),
      )?,
      layers,
      heads: config.num_attention_heads,
      head_dim: config.head_dim,
      max_positions: config.max_position_embeddings,
    })
  }

  pub fn embed(&self, ids: &Tensor) -> Result<Tensor> {
    Ok(self.embeddings.forward(ids)?.to_dtype(self.scale.dtype())?)
  }

  pub fn forward(&self, input: &EncoderInput, embeddings: &Tensor) -> Result<Tensor> {
    let seq = embeddings.dim(1)?;
    let mask = AttentionMask::padding(
      input.attention_mask,
      input.lengths,
      self.heads,
      self.head_dim,
      embeddings.dtype(),
    )?;
    // PaliGemma numbers the entire image and text prefix together, starting at position one.
    let (cos, sin) = self.rope.table();
    let cos = cos.narrow(0, 1, seq)?;
    let sin = sin.narrow(0, 1, seq)?;
    let mut hidden = embeddings.broadcast_mul(&self.scale)?;
    for layer in &self.layers {
      hidden = layer.forward(&hidden, &cos, &sin, &mask)?;
    }
    self.norm.forward(&hidden)
  }
}
