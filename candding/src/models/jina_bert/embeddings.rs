use candle_core::DType;
use candle_core::Module;
use candle_core::Tensor;
use candle_nn::Embedding;
use candle_nn::VarBuilder;
use candle_nn::embedding;

use super::config::JinaBertConfig;
use crate::error::Result;
use crate::layers::layer_norm::LayerNorm;

/// `LayerNorm(word_embeddings(input_ids) + token_type_embeddings(token_type_ids))` and nothing else. **There is
/// no position table**: `position_embedding_type` is `"alibi"`, `JinaBertEmbeddings.__init__` builds
/// `self.position_embeddings` only when it is not, and no jina header carries
/// `embeddings.position_embeddings.weight`. **There is a token-type table**, `[2, hidden]` in all six headers,
/// and row 0 is read for every token of every single-sequence input, because the reference falls back to its
/// registered all-zero buffer when the caller passes no ids. Dropping that term costs a measured minimum cosine
/// of 0.9333 on `small-en` and 0.9746 on `base-en`. This family's embeddings do not depend on the row lengths at
/// all, which is the visible difference from XLM-RoBERTa's and MPNet's.
pub struct JinaBertEmbeddings {
  word: Embedding,
  token_type: Embedding,
  layer_norm: LayerNorm,
}

impl JinaBertEmbeddings {
  pub fn load(config: &JinaBertConfig, vb: VarBuilder) -> Result<Self> {
    Ok(Self {
      word: embedding(
        config.vocab_size,
        config.hidden_size,
        vb.pp("word_embeddings"),
      )?,
      token_type: embedding(
        config.type_vocab_size,
        config.hidden_size,
        vb.pp("token_type_embeddings"),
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

  /// The add is plain rather than broadcast because both terms are already `(batch, seq, hidden)`.
  pub fn forward(&self, input_ids: &Tensor, token_type_ids: &Tensor) -> Result<Tensor> {
    let summed = (self.word.forward(input_ids)? + self.token_type.forward(token_type_ids)?)?;
    Ok(self.layer_norm.forward(&summed)?)
  }
}
