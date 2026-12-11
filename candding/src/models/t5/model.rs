use candle_core::DType;
use candle_core::Module;
use candle_core::Tensor;
use candle_nn::Embedding;
use candle_nn::VarBuilder;
use candle_nn::embedding;

use super::config::T5Config;
use super::layer::T5Block;
use crate::error::Result;
use crate::layers::mask::AttentionMask;
use crate::layers::relative_attention_bias::RelativeAttentionBias;
use crate::layers::rms_norm::RmsNorm;
use crate::layers::rms_norm::RmsNormStyle;
use crate::models::Encoder;
use crate::models::EncoderInput;

pub struct T5EncoderModel {
  tokens: Embedding,
  bias: RelativeAttentionBias,
  blocks: Vec<T5Block>,
  final_norm: RmsNorm,
  config: T5Config,
}

impl T5EncoderModel {
  pub fn load(config: T5Config, vb: VarBuilder) -> Result<Self> {
    config.ensure_supported()?;
    let encoder = vb.pp("encoder");
    // Both published safetensors keep the encoder name for this tied weight. Other T5 saves keep shared.weight.
    let tokens = if encoder.contains_tensor("embed_tokens.weight") {
      encoder.pp("embed_tokens")
    } else {
      vb.pp("shared")
    };
    let tokens = embedding(config.vocab_size, config.d_model, tokens)?;
    let bias = RelativeAttentionBias::load(
      encoder.pp("block.0.layer.0.SelfAttention.relative_attention_bias"),
      config.relative_attention_num_buckets,
      config.relative_attention_max_distance,
      config.num_heads,
    )?;
    let blocks = (0..config.num_layers)
      .map(|i| T5Block::load(&config, encoder.pp(format!("block.{i}"))))
      .collect::<Result<Vec<_>>>()?;
    let final_norm = RmsNorm::load(
      encoder.pp("final_layer_norm"),
      config.d_model,
      config.layer_norm_epsilon,
      RmsNormStyle::Scale,
    )?;
    Ok(Self {
      tokens,
      bias,
      blocks,
      final_norm,
      config,
    })
  }
}

impl Encoder for T5EncoderModel {
  fn forward(&self, input: &EncoderInput) -> Result<Tensor> {
    let mut hidden = self.tokens.forward(input.input_ids)?;
    let bias = self.bias.forward(hidden.dim(1)?, hidden.device())?;
    let mask = AttentionMask::padding_with_bias(
      input.attention_mask,
      input.lengths,
      &bias,
      self.config.num_heads,
      self.config.d_kv,
      hidden.dtype(),
    )?;
    for block in &self.blocks {
      hidden = block.forward(&hidden, &mask)?;
    }
    self.final_norm.forward_in_weight_dtype(&hidden)
  }

  fn hidden_size(&self) -> usize {
    self.config.d_model
  }

  fn max_position_embeddings(&self) -> usize {
    self.config.n_positions.unwrap_or(usize::MAX)
  }

  fn weights_dtype(&self) -> DType {
    self.tokens.embeddings().dtype()
  }
}
