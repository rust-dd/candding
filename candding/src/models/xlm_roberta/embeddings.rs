use candle_core::DType;
use candle_core::Module;
use candle_core::Tensor;
use candle_nn::Embedding;
use candle_nn::VarBuilder;
use candle_nn::embedding;

use super::config::XlmRobertaConfig;
use crate::error::Result;
use crate::layers::layer_norm::LayerNorm;

pub struct XlmRobertaEmbeddings {
  word: Embedding,
  position: Embedding,
  token_type: Embedding,
  layer_norm: LayerNorm,
  pad: u32,
}

impl XlmRobertaEmbeddings {
  pub fn load(config: &XlmRobertaConfig, vb: VarBuilder) -> Result<Self> {
    Ok(Self {
      word: embedding(
        config.bert.vocab_size,
        config.bert.hidden_size,
        vb.pp("word_embeddings"),
      )?,
      position: embedding(
        config.bert.max_position_embeddings,
        config.bert.hidden_size,
        vb.pp("position_embeddings"),
      )?,
      token_type: embedding(
        config.bert.type_vocab_size,
        config.bert.hidden_size,
        vb.pp("token_type_embeddings"),
      )?,
      layer_norm: LayerNorm::load(
        vb.pp("LayerNorm"),
        config.bert.hidden_size,
        config.bert.layer_norm_eps,
      )?,
      pad: config.pad_token_id as u32,
    })
  }

  /// The dtype the word embedding table loaded in, `Encoder::weights_dtype`'s answer for this family.
  pub(super) fn weights_dtype(&self) -> DType {
    self.word.embeddings().dtype()
  }

  /// Token types come first and positions second, the order transformers adds them in before normalizing. The
  /// token-type table has a single row for these checkpoints and its values are not zero, so the lookup runs
  /// unconditionally; the position lookup is a plain add because `positions` is already `(batch, seq)`.
  pub fn forward(&self, input_ids: &Tensor, token_type_ids: &Tensor) -> Result<Tensor> {
    let positions = position_ids(input_ids, self.pad)?;
    let summed = (self.word.forward(input_ids)? + self.token_type.forward(token_type_ids)?)?;
    let summed = (summed + self.position.forward(&positions)?)?;
    Ok(self.layer_norm.forward(&summed)?)
  }
}

/// transformers' `create_position_ids_from_input_ids`, `(cumsum(input_ids != pad) * (input_ids != pad)) + pad` per
/// row, read from the ids themselves: every id that is not `pad` takes the next number from `pad + 1` on, and every
/// `pad` id takes `pad`, the row `nn.Embedding` zero-initializes and never trains. That is each padded column, and
/// also a real token whose id is the pad id: the added-token matcher splits the text `<pad>` out as that id in every
/// XLM-RoBERTa tokenizer the catalog ships, and the reference then numbers every later token one row lower than its
/// column. A row with no pad id among its real tokens numbers them `pad + 1 ..= pad + length`, the same as numbering
/// by length. The ids are read back to the host, numbered there into one `Vec<u32>` and moved back once, as
/// `bert/embeddings.rs` moves its `arange`.
pub fn position_ids(input_ids: &Tensor, pad: u32) -> Result<Tensor> {
  let rows = input_ids.to_vec2::<u32>()?;
  let (batch, seq) = input_ids.dims2()?;
  let mut ids = Vec::with_capacity(batch * seq);
  for row in &rows {
    let mut numbered = pad;
    ids.extend(row.iter().map(|&id| {
      if id == pad {
        return pad;
      }
      numbered += 1;
      numbered
    }));
  }
  Ok(Tensor::from_vec(ids, (batch, seq), input_ids.device())?)
}
