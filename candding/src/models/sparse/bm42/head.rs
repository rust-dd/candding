//! `Bm42Sparse`: the last BERT layer's CLS-attention row, reduced to one score per whole word.

use candle_core::DType;

use super::pooling;
use crate::error::Result;
use crate::models::Encoder;
use crate::models::EncoderInput;
use crate::models::SparseModel;
use crate::models::bert::BertModel;
use crate::models::sparse::stopwords::Stopwords;
use crate::sparse::SparseEmbedding;

/// `sentence-transformers/all-MiniLM-L6-v2`'s sparse head. `bert` is the concrete encoder, not `Box<dyn
/// Encoder>` the way every other sparse head in this catalog holds its own: this is the one head whose forward
/// pass needs `BertModel::forward_with_attention`, an entry point the shared `Encoder` trait does not declare,
/// so a trait object could not reach it. `vocab_size` is captured from `BertConfig` at load time
/// (`models::load_sparse`'s own `SparseHead::Bm42` arm) rather than read back off `bert`, which exposes no
/// accessor for it; `token_text` is the encoder's own id-indexed WordPiece surface text, read once the same way
/// `MiniCoilFiles` reads it for `minicoil`. `stopwords` is parsed once here, from a file compiled into this
/// crate rather than fetched from anywhere — see this module's own doc comment for why there is no second
/// repository to fetch it from.
pub struct Bm42Sparse {
  bert: BertModel,
  vocab_size: usize,
  token_text: Vec<String>,
  stopwords: Stopwords,
}

impl Bm42Sparse {
  pub fn new(bert: BertModel, vocab_size: usize, token_text: Vec<String>) -> Self {
    Self {
      bert,
      vocab_size,
      token_text,
      stopwords: Stopwords::parse(include_str!("../english_stopwords.txt")),
    }
  }

  /// The last layer's attention from the first position, averaged over the heads, as the reference's
  /// `np.mean(model_output[:, :, 0], axis=1)`; padded keys are already exactly zero after the masked softmax, so the
  /// reference's extra multiply by the attention mask is skipped.
  fn pooled_attention(&self, input: &EncoderInput) -> Result<Vec<Vec<f32>>> {
    let (_hidden, weights) = self.bert.forward_with_attention(input)?;
    let cls_row = weights.narrow(2, 0, 1)?.squeeze(2)?;
    let pooled = cls_row.mean(1)?.to_dtype(DType::F32)?;
    Ok(pooled.to_vec2::<f32>()?)
  }
}

impl SparseModel for Bm42Sparse {
  /// The passage path: real attention weights from a real forward pass, reduced by `pooling::pool_row`.
  fn forward(&self, input: &EncoderInput) -> Result<Vec<SparseEmbedding>> {
    let pooled_rows = self.pooled_attention(input)?;
    let id_rows = input.input_ids.to_vec2::<u32>()?;
    Ok(
      pooled_rows
        .iter()
        .zip(id_rows.iter())
        .zip(input.lengths.iter())
        .map(|((pooled, ids), &len)| {
          let len = len.min(ids.len()).min(pooled.len());
          pooling::pool_row(
            &pooled[..len],
            &ids[..len],
            &self.token_text,
            &self.stopwords,
          )
        })
        .collect(),
    )
  }

  /// The query path: `Bm42.query_embed` never touches the encoder at all (`bm42.py:330-349`), so neither does
  /// this — no forward pass, no attention weight, only `input.input_ids` reconstructed, filtered and hashed at a
  /// flat weight. Overrides `SparseModel`'s own default (which would call `forward`, running the encoder for
  /// nothing) because this head, like `minicoil`, has a real query/passage distinction — unlike the two SPLADE
  /// heads and `M3Linear`, whose own references never define one.
  fn forward_query(&self, input: &EncoderInput) -> Result<Vec<SparseEmbedding>> {
    let id_rows = input.input_ids.to_vec2::<u32>()?;
    Ok(
      id_rows
        .iter()
        .zip(input.lengths.iter())
        .map(|(ids, &len)| {
          let len = len.min(ids.len());
          pooling::pool_query_row(&ids[..len], &self.token_text, &self.stopwords)
        })
        .collect(),
    )
  }

  fn vocab_size(&self) -> usize {
    self.vocab_size
  }

  fn max_position_embeddings(&self) -> usize {
    self.bert.max_position_embeddings()
  }

  fn weights_dtype(&self) -> DType {
    self.bert.weights_dtype()
  }
}

#[cfg(test)]
mod tests;
