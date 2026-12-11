use candle_core::DType;
use candle_core::Module;
use candle_core::Tensor;
use candle_nn::Embedding;
use candle_nn::Linear;
use candle_nn::VarBuilder;
use candle_nn::embedding;
use candle_nn::linear_no_bias;

use super::config::ClipConfig;
use super::config::TextConfig;
use super::layer::ClipTransformer;
use crate::Pooling;
use crate::Result;
use crate::layers::layer_norm::LayerNorm;
use crate::layers::mask::AttentionMask;
use crate::layers::mask::check_lengths;
use crate::layers::mask::mask_min;
use crate::models::Encoder;
use crate::models::EncoderInput;

pub struct ClipTextModel {
  config: TextConfig,
  tokens: Embedding,
  positions: Tensor,
  encoder: ClipTransformer,
  norm: LayerNorm,
  projection: Linear,
}

impl ClipTextModel {
  pub fn load(config_json: &str, vb: VarBuilder) -> Result<Self> {
    let config: ClipConfig = serde_json::from_str(config_json)?;
    let projection_dim = config.projection_dim;
    let config = config.text();
    let hidden = config.hidden_size;
    let tower = vb.pp("text_model");
    let embeddings = tower.pp("embeddings");
    let encoder = ClipTransformer::load(
      &config.layers,
      hidden,
      config.num_attention_heads,
      config.intermediate_size,
      tower.clone(),
    )?;
    Ok(Self {
      tokens: embedding(config.vocab_size, hidden, embeddings.pp("token_embedding"))?,
      positions: embeddings.get(
        (config.max_position_embeddings, hidden),
        "position_embedding.weight",
      )?,
      norm: LayerNorm::load(
        tower.pp("final_layer_norm"),
        hidden,
        config.layers.layer_norm_eps,
      )?,
      projection: linear_no_bias(hidden, projection_dim, vb.pp("text_projection"))?,
      encoder,
      config,
    })
  }

  fn mask(&self, input: &EncoderInput) -> Result<AttentionMask> {
    let (batch, seq) = input.attention_mask.dims2()?;
    check_lengths(input.lengths, batch)?;
    let heads = self.config.num_attention_heads;
    let head_dim = self.config.hidden_size / heads;
    let dtype = self.weights_dtype();
    let device = input.attention_mask.device();
    if input.lengths.iter().all(|&len| len == seq) {
      return AttentionMask::causal(seq, head_dim, dtype, device);
    }

    // Padded query positions still have hidden states. They attend to the earlier real keys only.
    let pos = Tensor::arange(0u32, seq as u32, device)?;
    let future = pos.unsqueeze(0)?.broadcast_gt(&pos.unsqueeze(1)?)?;
    let bias = future
      .to_dtype(DType::F32)?
      .affine(mask_min(dtype), 0.0)?
      .reshape((1, 1, seq, seq))?;
    AttentionMask::padding_with_bias(
      input.attention_mask,
      input.lengths,
      &bias,
      heads,
      head_dim,
      dtype,
    )
  }

  fn eos_states(&self, ids: &Tensor, hidden: &Tensor) -> Result<Tensor> {
    let (batch, seq, width) = hidden.dims3()?;
    // Early checkpoints record EOS as 2. OpenAI's original vocabulary puts EOT at the highest ID.
    let matches = if self.config.eos_token_id == 2 {
      ids.broadcast_eq(&ids.max_keepdim(1)?)?
    } else {
      ids.eq(self.config.eos_token_id)?
    };
    // Break ties by position, including the reference's position-zero fallback when EOS is absent.
    let priority = Tensor::from_iter((1..=seq as u32).rev(), ids.device())?;
    let indices = matches
      .to_dtype(DType::U32)?
      .affine(seq as f64, 0.)?
      .broadcast_add(&priority)?
      .argmax(1)?
      .reshape((batch, 1, 1))?
      .broadcast_as((batch, 1, width))?
      .contiguous()?;
    Ok(hidden.gather(&indices, 1)?.squeeze(1)?)
  }
}

impl Encoder for ClipTextModel {
  fn forward(&self, input: &EncoderInput) -> Result<Tensor> {
    let (_, seq) = input.input_ids.dims2()?;
    let positions = self.positions.narrow(0, 0, seq)?;
    let hidden = self
      .tokens
      .forward(input.input_ids)?
      .broadcast_add(&positions)?;
    let hidden = self.encoder.forward(hidden, &self.mask(input)?)?;
    Ok(self.norm.forward(&hidden)?)
  }

  fn forward_pooled(&self, input: &EncoderInput, pooling: Pooling) -> Result<Tensor> {
    let hidden = self.forward(input)?;
    let pooled = match pooling {
      Pooling::Eos => self.eos_states(input.input_ids, &hidden)?,
      other => crate::pooling::pool(other, &hidden, input.attention_mask, input.lengths)?,
    };
    Ok(self.projection.forward(&pooled)?)
  }

  fn hidden_size(&self) -> usize {
    self.config.hidden_size
  }

  fn output_size(&self) -> usize {
    self.projection.weight().dims()[0]
  }

  fn max_position_embeddings(&self) -> usize {
    self.config.max_position_embeddings
  }

  fn weights_dtype(&self) -> DType {
    self.tokens.embeddings().dtype()
  }
}
