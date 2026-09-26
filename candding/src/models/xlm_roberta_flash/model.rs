use candle_core::DType;
use candle_core::Tensor;
use candle_nn::VarBuilder;

use super::config::XlmRobertaFlashConfig;
use super::embeddings::XlmRobertaFlashEmbeddings;
use super::layer::XlmRobertaFlashLayer;
use crate::error::Result;
use crate::layers::mask::AttentionMask;
use crate::layers::rope::RotaryEmbedding;
use crate::models::Encoder;
use crate::models::EncoderInput;

pub struct XlmRobertaFlashModel {
  embeddings: XlmRobertaFlashEmbeddings,
  layers: Vec<XlmRobertaFlashLayer>,
  rope: RotaryEmbedding,
  config: XlmRobertaFlashConfig,
}

/// Manual because `XlmRobertaFlashEmbeddings`, `XlmRobertaFlashLayer` and `RotaryEmbedding` don't derive `Debug`;
/// tests need it for `unwrap_err`.
impl std::fmt::Debug for XlmRobertaFlashModel {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("XlmRobertaFlashModel")
      .finish_non_exhaustive()
  }
}

impl XlmRobertaFlashModel {
  /// The published checkpoint's tensors are all prefixed `roberta.` (`modeling_xlm_roberta.py`'s own ColBERT
  /// wrapper holds a plain `XLMRobertaModel` under that attribute name, the same shape
  /// `models::bert`'s `bert.*` prefix and `models::xlm_roberta`'s own doc comment on `BAAI/bge-m3` already
  /// describe for the sibling Stanford-ColBERT checkpoints' `bert.*`); this probes for the bare names first and
  /// falls back to the prefix, so a future checkpoint that publishes the bare encoder still loads. `pooler.dense.*`
  /// is present and never requested, as in every other family here.
  pub fn load(config: XlmRobertaFlashConfig, vb: VarBuilder) -> Result<Self> {
    config.ensure_supported()?;
    let vb = if vb.contains_tensor("embeddings.word_embeddings.weight") {
      vb
    } else {
      vb.pp("roberta")
    };
    let embeddings = XlmRobertaFlashEmbeddings::load(&config, vb.clone())?;
    let layers = (0..config.num_hidden_layers)
      .map(|i| XlmRobertaFlashLayer::load(&config, vb.pp(format!("encoder.layers.{i}"))))
      .collect::<Result<Vec<_>>>()?;
    let rope = RotaryEmbedding::new(
      config.head_dim(),
      config.max_position_embeddings,
      config.rotary_emb_base,
      vb.dtype(),
      vb.device(),
    )?;
    Ok(Self {
      embeddings,
      layers,
      rope,
      config,
    })
  }
}

impl Encoder for XlmRobertaFlashModel {
  fn forward(&self, input: &EncoderInput) -> Result<Tensor> {
    let mut hidden = self
      .embeddings
      .forward(input.input_ids, input.token_type_ids)?;
    let mask = AttentionMask::padding(
      input.attention_mask,
      input.lengths,
      self.config.num_attention_heads,
      self.config.head_dim(),
      hidden.dtype(),
    )?;
    for layer in &self.layers {
      hidden = layer.forward(&hidden, &mask, &self.rope)?;
    }
    Ok(hidden)
  }

  fn hidden_size(&self) -> usize {
    self.config.hidden_size
  }

  /// The declared maximum, not a table height minus an offset: unlike `models::xlm_roberta`'s learned table,
  /// nothing here indexes a position table at all (`models::jina_bert::JinaBertModel::max_position_embeddings`'s
  /// own doc makes the identical point for ALiBi, a different computed positional mechanism with the same
  /// consequence). A longer request does not go out of bounds; it leaves the trained range and costs quadratic
  /// attention memory.
  fn max_position_embeddings(&self) -> usize {
    self.config.max_position_embeddings
  }

  fn weights_dtype(&self) -> DType {
    self.embeddings.weights_dtype()
  }
}

#[cfg(test)]
mod tests;
