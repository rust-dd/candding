use candle_core::DType;
use candle_core::Module;
use candle_core::Tensor;
use candle_nn::Embedding;
use candle_nn::VarBuilder;
use candle_nn::embedding;

use super::config::MPNetConfig;
use super::config::PADDING_IDX;
use super::config::POSITION_OFFSET;
use crate::error::Result;
use crate::layers::layer_norm::LayerNorm;
use crate::models::xlm_roberta::embeddings::position_ids;

/// There is no token-type table: `MPNetConfig` has no `type_vocab_size`, `MPNetEmbeddings` builds no
/// `token_type_embeddings`, and the safetensors header has no such tensor. `EncoderInput.token_type_ids` is
/// therefore ignored by this family, as it is by Qwen3 and Gemma3 and unlike BERT and XLM-RoBERTa.
pub struct MPNetEmbeddings {
  word: Embedding,
  position: Embedding,
  layer_norm: LayerNorm,
}

impl MPNetEmbeddings {
  pub fn load(config: &MPNetConfig, vb: VarBuilder) -> Result<Self> {
    Ok(Self {
      word: embedding(
        config.vocab_size,
        config.hidden_size,
        vb.pp("word_embeddings"),
      )?,
      position: embedding(
        config.max_position_embeddings,
        config.hidden_size,
        vb.pp("position_embeddings"),
      )?,
      layer_norm: LayerNorm::load(
        vb.pp("LayerNorm"),
        config.hidden_size,
        config.layer_norm_eps,
      )?,
    })
  }

  /// The dtype the word embedding table loaded in, `Encoder::weights_dtype`'s answer for this family.
  pub(super) fn weights_dtype(&self) -> DType {
    self.word.embeddings().dtype()
  }

  /// `LayerNorm(word_embeddings(input_ids) + position_embeddings(position_ids))` and nothing else. The numbering is
  /// `xlm_roberta::embeddings::position_ids`, the closed form of transformers'
  /// `(cumsum(input_ids != pad) * (input_ids != pad)) + pad`, with this family's literals: entry `(b, i)` is
  /// `2 + i` for `i < lengths[b]` and 1 otherwise. The add is plain rather than broadcast because `positions` is
  /// already `(batch, seq)`.
  pub fn forward(&self, input_ids: &Tensor, lengths: &[usize]) -> Result<Tensor> {
    let (batch, seq) = input_ids.dims2()?;
    debug_assert_eq!(lengths.len(), batch, "one length per row");
    let positions = position_ids(
      lengths,
      seq,
      PADDING_IDX,
      POSITION_OFFSET,
      input_ids.device(),
    )?;
    let summed = (self.word.forward(input_ids)? + self.position.forward(&positions)?)?;
    Ok(self.layer_norm.forward(&summed)?)
  }
}
