use candle_core::DType;
use candle_core::Device;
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
  offset: u32,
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
      offset: config.position_offset(),
    })
  }

  /// The dtype the word embedding table loaded in, `Encoder::weights_dtype`'s answer for this family.
  pub(super) fn weights_dtype(&self) -> DType {
    self.word.embeddings().dtype()
  }

  /// Token types come first and positions second, the order transformers adds them in before normalizing. The
  /// token-type table has a single row for these checkpoints and its values are not zero, so the lookup runs
  /// unconditionally; the position lookup is a plain add because `positions` is already `(batch, seq)`.
  pub fn forward(
    &self,
    input_ids: &Tensor,
    token_type_ids: &Tensor,
    lengths: &[usize],
  ) -> Result<Tensor> {
    let (batch, seq) = input_ids.dims2()?;
    debug_assert_eq!(lengths.len(), batch, "one length per row");
    let positions = position_ids(lengths, seq, self.pad, self.offset, input_ids.device())?;
    let summed = (self.word.forward(input_ids)? + self.token_type.forward(token_type_ids)?)?;
    let summed = (summed + self.position.forward(&positions)?)?;
    Ok(self.layer_norm.forward(&summed)?)
  }
}

/// transformers builds the ids as `(cumsum(input_ids != pad) * (input_ids != pad)) + pad`. Right padding makes
/// that a closed form: row `b` numbers its real tokens `pad + 1 ..= pad + lengths[b]` and leaves every padded
/// column at `pad`, which is the row `nn.Embedding` zero-initializes and never trains. The ids are built as one
/// `Vec<u32>` on the CPU and moved once, as `bert/embeddings.rs` does with its `arange`. The closed form reads
/// the lengths where the reference reads the ids, so the two differ only for text whose tokenizer emits the pad id
/// as a real token: transformers would skip it in the numbering and this does not. No catalog tokenizer produces
/// that id from text.
pub fn position_ids(
  lengths: &[usize],
  seq: usize,
  pad: u32,
  offset: u32,
  device: &Device,
) -> Result<Tensor> {
  let mut ids = Vec::with_capacity(lengths.len() * seq);
  for &length in lengths {
    for i in 0..seq {
      ids.push(if i < length { offset + i as u32 } else { pad });
    }
  }
  Ok(Tensor::from_vec(ids, (lengths.len(), seq), device)?)
}
