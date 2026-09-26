//! Word embeddings alone: ModernBERT has no position table and no token-type table, every positional signal is
//! carried by the rotary embeddings `ModernBertAttention` applies, and `EncoderInput::token_type_ids` is ignored
//! by this family.

use candle_core::DType;
use candle_core::Module;
use candle_core::Tensor;
use candle_nn::Embedding;
use candle_nn::VarBuilder;
use candle_nn::embedding;

use super::config::ModernBertConfig;
use crate::error::Result;
use crate::layers::layer_norm::LayerNorm;

/// `tok` and `norm` both sit under the `embeddings.` prefix (`embeddings.tok_embeddings.weight`,
/// `embeddings.norm.weight`); the norm is weight-only, matching `norm_bias: false`.
pub struct ModernBertEmbeddings {
  tok: Embedding,
  norm: LayerNorm,
}

impl ModernBertEmbeddings {
  /// `vb` is the model's root `VarBuilder`.
  pub fn load(config: &ModernBertConfig, vb: VarBuilder) -> Result<Self> {
    let embeddings = vb.pp("embeddings");
    Ok(Self {
      tok: embedding(
        config.vocab_size,
        config.hidden_size,
        embeddings.pp("tok_embeddings"),
      )?,
      norm: LayerNorm::load_without_bias(
        embeddings.pp("norm"),
        config.hidden_size,
        config.norm_eps,
      )?,
    })
  }

  /// The dtype the word embedding table loaded in, `Encoder::weights_dtype`'s answer for this family.
  pub(super) fn weights_dtype(&self) -> DType {
    self.tok.embeddings().dtype()
  }

  /// The reference is `norm(tok_embeddings(input_ids))` (`modeling_modernbert.py:70`) with no scaling and no
  /// other table added in.
  pub fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
    Ok(self.norm.forward(&self.tok.forward(input_ids)?)?)
  }
}
