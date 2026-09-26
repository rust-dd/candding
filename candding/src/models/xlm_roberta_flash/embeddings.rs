use candle_core::DType;
use candle_core::Module;
use candle_core::Tensor;
use candle_nn::Embedding;
use candle_nn::VarBuilder;
use candle_nn::embedding;

use super::config::XlmRobertaFlashConfig;
use crate::error::Result;
use crate::layers::layer_norm::LayerNorm;

/// Word and token-type lookups, summed and normalized. There is no position lookup at all: this family's
/// positions are rotary and applied inside attention (`super::attention`), never added here the way
/// `models::xlm_roberta::XlmRobertaEmbeddings` adds a learned position table.
pub struct XlmRobertaFlashEmbeddings {
  word: Embedding,
  token_type: Embedding,
  layer_norm: LayerNorm,
}

impl XlmRobertaFlashEmbeddings {
  /// `vb` is the encoder's own root (after `model::XlmRobertaFlashModel::load`'s prefix probe), not a
  /// `vb.pp("embeddings")` already scoped to that subtree: `word_embeddings` and `token_type_embeddings` live
  /// under `embeddings.*`, but the checkpoint's own `emb_ln` LayerNorm is a sibling of `embeddings` rather than
  /// nested inside it (`modeling_xlm_roberta.py`'s `XLMRobertaModel.__init__` builds `self.embeddings` and
  /// `self.emb_ln` as two separate attributes), so this reads two different prefixes off one root instead of one
  /// prefix `model.rs` could hand it directly.
  pub fn load(config: &XlmRobertaFlashConfig, vb: VarBuilder) -> Result<Self> {
    Ok(Self {
      word: embedding(
        config.vocab_size,
        config.hidden_size,
        vb.pp("embeddings").pp("word_embeddings"),
      )?,
      token_type: embedding(
        config.type_vocab_size,
        config.hidden_size,
        vb.pp("embeddings").pp("token_type_embeddings"),
      )?,
      layer_norm: LayerNorm::load(vb.pp("emb_ln"), config.hidden_size, config.layer_norm_eps)?,
    })
  }

  /// The dtype the word embedding table loaded in, `Encoder::weights_dtype`'s answer for this family.
  pub(super) fn weights_dtype(&self) -> DType {
    self.word.embeddings().dtype()
  }

  pub fn forward(&self, input_ids: &Tensor, token_type_ids: &Tensor) -> Result<Tensor> {
    let summed = (self.word.forward(input_ids)? + self.token_type.forward(token_type_ids)?)?;
    Ok(self.layer_norm.forward(&summed)?)
  }
}
