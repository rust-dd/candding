use candle_core::DType;
use candle_core::Tensor;
use candle_nn::VarBuilder;

use super::alibi::AlibiBias;
use super::alibi::AlibiSlopeVariant;
use super::config::JinaBertConfig;
use super::embeddings::JinaBertEmbeddings;
use super::layer::JinaBertLayer;
use super::variant::Variant;
use crate::error::Result;
use crate::layers::mask::AttentionMask;
use crate::models::Encoder;
use crate::models::EncoderInput;

pub struct JinaBertModel {
  embeddings: JinaBertEmbeddings,
  alibi: AlibiBias,
  layers: Vec<JinaBertLayer>,
  config: JinaBertConfig,
}

/// Manual because the blocks don't derive `Debug`; the tests need it for `unwrap_err`.
impl std::fmt::Debug for JinaBertModel {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("JinaBertModel").finish_non_exhaustive()
  }
}

impl JinaBertModel {
  /// There is no prefix probe: none of the six carries a `bert.` prefix and none carries `lm_head.*`, despite
  /// five of them declaring `JinaBertForMaskedLM`. `pooler.dense.*` is present in all six and is never requested,
  /// exactly as in the BERT, XLM-RoBERTa and MPNet families. `AlibiBias` is built from the config and never from
  /// the weights: ALiBi is computed, not learned.
  ///
  /// The block shape is probed once, from layer 0's header, and handed to every layer. Probing per layer would
  /// answer the same for all six checkpoints and would hide a header that disagreed between layers; probing once
  /// makes such a header fail the load loudly on the first layer that departs from layer 0.
  ///
  /// `alibi_variant` is not readable from either the header or `config.json` the way `variant` above is: it is a
  /// fact about which *reference implementation repository* a checkpoint's own `auto_map` names, unknowable from
  /// any artifact this loader reads (`alibi::AlibiSlopeVariant`'s own doc has the measured evidence). Every
  /// caller has to say so explicitly rather than get a silent default — `models::mod::load_encoder`'s dense
  /// dispatch always passes `Canonical`, the fact true of all six shipped embeddings checkpoints, and only
  /// `models::rerank::bert_pooler`'s `"jina_bert"` arm ever passes anything else.
  pub fn load(
    config: JinaBertConfig,
    vb: VarBuilder,
    alibi_variant: AlibiSlopeVariant,
  ) -> Result<Self> {
    config.ensure_supported()?;
    let variant = Variant::probe(&vb);
    let embeddings = JinaBertEmbeddings::load(&config, vb.pp("embeddings"))?;
    let layers = (0..config.num_hidden_layers)
      .map(|i| JinaBertLayer::load(&config, variant, vb.pp(format!("encoder.layer.{i}"))))
      .collect::<Result<Vec<_>>>()?;
    Ok(Self {
      embeddings,
      alibi: AlibiBias::new(config.num_attention_heads, alibi_variant),
      layers,
      config,
    })
  }
}

impl Encoder for JinaBertModel {
  /// ALiBi is built once for the whole encoder at the batch's own length and reaches every layer inside the mask,
  /// because that is where the reference adds it: after the scale, before the softmax, with the same arithmetic
  /// as the padding term. The reference rebuilds `attention_mask + bias` inside every attention block; this
  /// builds it once.
  fn forward(&self, input: &EncoderInput) -> Result<Tensor> {
    let mut hidden = self
      .embeddings
      .forward(input.input_ids, input.token_type_ids)?;
    let seq = hidden.dim(1)?;
    let bias = self.alibi.forward(seq, hidden.device())?;
    let mask = AttentionMask::padding_with_bias(
      input.attention_mask,
      input.lengths,
      &bias,
      self.config.num_attention_heads,
      self.config.head_dim(),
      hidden.dtype(),
    )?;
    for layer in &self.layers {
      hidden = layer.forward(&hidden, &mask)?;
    }
    Ok(hidden)
  }

  fn hidden_size(&self) -> usize {
    self.config.hidden_size
  }

  /// 8192 for all six, and nothing indexes a table at that bound — ALiBi is computed, so a longer request would
  /// not go out of bounds, it would leave the trained range and cost quadratic memory. It is also every entry's
  /// `default_max_length`, so the builder's `min` against this never fires unless a caller asks for more.
  fn max_position_embeddings(&self) -> usize {
    self.config.max_position_embeddings
  }

  fn weights_dtype(&self) -> DType {
    self.embeddings.weights_dtype()
  }
}

#[cfg(test)]
mod tests;
