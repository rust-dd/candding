use candle_core::DType;
use candle_core::Module;
use candle_core::Tensor;
use candle_nn::Embedding;
use candle_nn::VarBuilder;
use candle_nn::embedding;

use super::config::XlmRobertaFlashConfig;
use super::position::PositionScheme;
use crate::error::Result;
use crate::layers::layer_norm::LayerNorm;
use crate::models::xlm_roberta::embeddings::position_ids;

/// Word, position and token-type lookups, summed and normalized. The position lookup exists only under
/// `PositionScheme::Absolute`: a rotary checkpoint's positions are applied inside attention (`super::attention`)
/// and it publishes no table, which the reference expresses by building its embeddings with
/// `max_position_embeddings=-1` for any scheme but `absolute` (`modeling_xlm_roberta.py`, `XLMRobertaModel.__init__`).
pub struct XlmRobertaFlashEmbeddings {
  word: Embedding,
  /// `embeddings.position_embeddings`, `[max_position_embeddings, hidden]`, under the absolute scheme alone.
  position: Option<Embedding>,
  token_type: Embedding,
  layer_norm: LayerNorm,
  pad: u32,
  offset: u32,
}

impl XlmRobertaFlashEmbeddings {
  /// `vb` is the encoder's own root (after `model::XlmRobertaFlashModel::load`'s prefix probe), not a
  /// `vb.pp("embeddings")` already scoped to that subtree: `word_embeddings`, `position_embeddings` and
  /// `token_type_embeddings` live under `embeddings.*`, but the checkpoint's own `emb_ln` LayerNorm is a sibling of
  /// `embeddings` rather than nested inside it (`modeling_xlm_roberta.py`'s `XLMRobertaModel.__init__` builds
  /// `self.embeddings` and `self.emb_ln` as two separate attributes), so this reads two different prefixes off one
  /// root instead of one prefix `model.rs` could hand it directly. The position table is requested only under
  /// `scheme`'s absolute branch, so a rotary checkpoint, which has none, still loads.
  pub fn load(
    config: &XlmRobertaFlashConfig,
    vb: VarBuilder,
    scheme: PositionScheme,
  ) -> Result<Self> {
    let position = match scheme {
      PositionScheme::Rotary => None,
      PositionScheme::Absolute => Some(embedding(
        config.max_position_embeddings,
        config.hidden_size,
        vb.pp("embeddings").pp("position_embeddings"),
      )?),
    };
    Ok(Self {
      word: embedding(
        config.vocab_size,
        config.hidden_size,
        vb.pp("embeddings").pp("word_embeddings"),
      )?,
      position,
      token_type: embedding(
        config.type_vocab_size,
        config.hidden_size,
        vb.pp("embeddings").pp("token_type_embeddings"),
      )?,
      layer_norm: LayerNorm::load(vb.pp("emb_ln"), config.hidden_size, config.layer_norm_eps)?,
      pad: config.pad_token_id as u32,
      offset: config.position_offset(),
    })
  }

  /// The dtype the word embedding table loaded in, `Encoder::weights_dtype`'s answer for this family.
  pub(super) fn weights_dtype(&self) -> DType {
    self.word.embeddings().dtype()
  }

  /// The reference's own order, `embedding.py`'s `XLMRobertaEmbeddings.forward`: the word embedding, then the
  /// position embedding when there is a table, then the token-type embedding, then `emb_ln`. The positions are
  /// `models::xlm_roberta`'s numbering from the row lengths, `pad + 1` onward for real tokens and `pad` for padding,
  /// which is what the reference's `create_position_ids_from_input_ids` reads for the right-padded rows candding
  /// builds (`.superpowers/sdd/phase-5c-facts.md` §4 recorded 2..n+1 and 1 during a real batch).
  pub fn forward(
    &self,
    input_ids: &Tensor,
    token_type_ids: &Tensor,
    lengths: &[usize],
  ) -> Result<Tensor> {
    let mut summed = self.word.forward(input_ids)?;
    if let Some(position) = &self.position {
      let (_, seq) = input_ids.dims2()?;
      let ids = position_ids(lengths, seq, self.pad, self.offset, input_ids.device())?;
      summed = (summed + position.forward(&ids)?)?;
    }
    let summed = (summed + self.token_type.forward(token_type_ids)?)?;
    Ok(self.layer_norm.forward(&summed)?)
  }
}
