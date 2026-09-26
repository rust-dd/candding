//! Word and token-type embeddings; there is no position table at all, because `rotary_emb_fraction` is 1.0 and the
//! reference builds a position table only when it is `<= 0`, which none of the three checkpoints do.

use candle_core::DType;
use candle_core::Module;
use candle_core::Tensor;
use candle_nn::Embedding;
use candle_nn::VarBuilder;
use candle_nn::embedding;

use super::config::NomicBertConfig;
use crate::error::Result;
use crate::layers::layer_norm::LayerNorm;

/// `word` and `token_type` sit under the `embeddings.` prefix (`embeddings.word_embeddings.weight`,
/// `embeddings.token_type_embeddings.weight`); `emb_ln` sits at the root, beside `encoder.`, not under
/// `embeddings.` itself.
pub struct NomicBertEmbeddings {
  word: Embedding,
  token_type: Embedding,
  emb_ln: LayerNorm,
}

impl NomicBertEmbeddings {
  /// `vb` is the model's root `VarBuilder`.
  pub fn load(config: &NomicBertConfig, vb: VarBuilder) -> Result<Self> {
    let embeddings = vb.pp("embeddings");
    Ok(Self {
      word: embedding(
        config.vocab_size,
        config.n_embd,
        embeddings.pp("word_embeddings"),
      )?,
      token_type: embedding(
        config.type_vocab_size,
        config.n_embd,
        embeddings.pp("token_type_embeddings"),
      )?,
      emb_ln: LayerNorm::load(vb.pp("emb_ln"), config.n_embd, config.layer_norm_epsilon)?,
    })
  }

  /// The dtype the word embedding table loaded in, `Encoder::weights_dtype`'s answer for this family.
  pub(super) fn weights_dtype(&self) -> DType {
    self.word.embeddings().dtype()
  }

  /// Row 0 of the token-type table reaches every token of a single-sequence input, the same fallback every other
  /// family without a second sequence relies on.
  pub fn forward(&self, input_ids: &Tensor, token_type_ids: &Tensor) -> Result<Tensor> {
    let summed = (self.word.forward(input_ids)? + self.token_type.forward(token_type_ids)?)?;
    Ok(self.emb_ln.forward(&summed)?)
  }
}
