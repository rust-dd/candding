use candle_core::DType;
use candle_core::Tensor;
use candle_nn::VarBuilder;

use super::config::BertConfig;
use super::embeddings::BertEmbeddings;
use super::layer::BertLayer;
use crate::error::Result;
use crate::layers::mask::AttentionMask;
use crate::models::Encoder;
use crate::models::EncoderInput;

pub struct BertModel {
  embeddings: BertEmbeddings,
  layers: Vec<BertLayer>,
  config: BertConfig,
}

impl BertModel {
  /// Accepts checkpoints with or without the `bert.` prefix.
  pub fn load(config: BertConfig, vb: VarBuilder) -> Result<Self> {
    let vb = if vb.contains_tensor("embeddings.word_embeddings.weight") {
      vb
    } else {
      vb.pp("bert")
    };
    let embeddings = BertEmbeddings::load(&config, vb.pp("embeddings"))?;
    let layers = (0..config.num_hidden_layers)
      .map(|i| BertLayer::load(&config, vb.pp(format!("encoder.layer.{i}"))))
      .collect::<Result<Vec<_>>>()?;
    Ok(Self {
      embeddings,
      layers,
      config,
    })
  }

  /// `(vocab, hidden)`: the token embedding table this encoder loaded, exposed so a tied sparse head
  /// (`SpladeSparse`) can read the same tensor instead of loading a second copy of it from the checkpoint's own
  /// `VarBuilder` — at `prithivida/Splade_PP_en_v1`'s own vocabulary that second copy was 89 MiB in F32.
  pub(crate) fn embed_tokens(&self) -> &Tensor {
    self.embeddings.word_embeddings()
  }

  /// The embeddings lookup and the padding mask, built once and shared by `forward` and `forward_with_attention`
  /// so the two entry points feed every layer the exact same starting hidden state and the exact same mask.
  fn embed_and_mask(&self, input: &EncoderInput) -> Result<(Tensor, AttentionMask)> {
    let hidden = self
      .embeddings
      .forward(input.input_ids, input.token_type_ids)?;
    let mask = AttentionMask::padding(
      input.attention_mask,
      input.lengths,
      self.config.num_attention_heads,
      self.config.head_dim(),
      hidden.dtype(),
    )?;
    Ok((hidden, mask))
  }

  /// Runs the same encoder `forward` does, except the last layer also hands back the attention weights its own
  /// softmax produced — `(batch, heads, seq, seq)` — beside the final hidden states, for
  /// `Qdrant/all_miniLM_L6_v2_with_attentions`'s sparse head to read the CLS row of. Every layer before the last
  /// still runs through `BertLayer::forward`, so a model built over this same encoder that never calls this method
  /// pays nothing for it; only the last layer takes the weight-returning path, once, per call. Public rather than
  /// crate-only like `embed_tokens`: unlike that accessor, this one has no caller in this crate yet — its sparse
  /// head is a later slice — so nothing here should assume the caller is internal.
  pub fn forward_with_attention(&self, input: &EncoderInput) -> Result<(Tensor, Tensor)> {
    let (mut hidden, mask) = self.embed_and_mask(input)?;
    let (last, rest) = self
      .layers
      .split_last()
      .expect("a loaded BertModel always has at least one layer");
    for layer in rest {
      hidden = layer.forward(&hidden, &mask)?;
    }
    last.forward_with_weights(&hidden, &mask)
  }
}

impl Encoder for BertModel {
  fn forward(&self, input: &EncoderInput) -> Result<Tensor> {
    let (mut hidden, mask) = self.embed_and_mask(input)?;
    for layer in &self.layers {
      hidden = layer.forward(&hidden, &mask)?;
    }
    Ok(hidden)
  }

  fn hidden_size(&self) -> usize {
    self.config.hidden_size
  }

  fn max_position_embeddings(&self) -> usize {
    self.config.max_position_embeddings
  }

  fn weights_dtype(&self) -> DType {
    self.embeddings.weights_dtype()
  }
}

#[cfg(test)]
mod tests;
