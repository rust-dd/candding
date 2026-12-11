use candle_core::DType;
use candle_core::Tensor;
use candle_nn::VarBuilder;

use super::config::Config;
use crate::Pooling;
use crate::Result;
use crate::models::Encoder;
use crate::models::EncoderInput;
use crate::models::jina_bert::AlibiSlopeVariant;
use crate::models::jina_bert::JinaBertConfig;
use crate::models::jina_bert::JinaBertModel;

/// The flash checkpoint uses the JinaBERT equations under the parameter names of its post-norm block.
fn flash_weight(name: &str) -> String {
  name
    .replace("embeddings.LayerNorm.", "emb_ln.")
    .replace("encoder.layer.", "encoder.layers.")
    .replace(".attention.self.Wqkv.", ".mixer.Wqkv.")
    .replace(".attention.output.dense.", ".mixer.out_proj.")
    .replace(".attention.output.LayerNorm.", ".norm1.")
    .replace(".mlp.layernorm.", ".norm2.")
}

pub struct JinaTextModel {
  encoder: JinaBertModel,
}

impl JinaTextModel {
  pub fn load(config_json: &str, vb: VarBuilder) -> Result<Self> {
    let c = Config::parse(config_json)?;
    let backbone = c.text_config.backbone(c.projection_dim)?;
    Self::from_backbone(backbone, vb)
  }

  pub(super) fn from_backbone(backbone: JinaBertConfig, vb: VarBuilder) -> Result<Self> {
    let vb = vb
      .pp("text_model.transformer")
      .rename_f(flash_weight)
      .root();
    Ok(Self {
      encoder: JinaBertModel::load(backbone, vb, AlibiSlopeVariant::Canonical)?,
    })
  }

  fn encode(&self, input: &EncoderInput) -> Result<(Tensor, Tensor, Vec<usize>)> {
    // The upstream tower rebuilds this mask from IDs. A literal [PAD] also masks an interior key.
    crate::layers::mask::check_lengths(input.lengths, input.input_ids.dim(0)?)?;
    let mask = input.input_ids.ne(0u32)?;
    let counts = mask.to_dtype(DType::U32)?.sum(1)?.to_vec1::<u32>()?;
    let counts: Vec<usize> = counts.into_iter().map(|n| n as usize).collect();
    let hidden = self.encoder.forward(&EncoderInput {
      input_ids: input.input_ids,
      token_type_ids: &input.input_ids.zeros_like()?,
      attention_mask: &mask,
      lengths: &counts,
    })?;
    Ok((hidden, mask, counts))
  }
}

impl Encoder for JinaTextModel {
  fn forward(&self, input: &EncoderInput) -> Result<Tensor> {
    Ok(self.encode(input)?.0)
  }

  fn forward_pooled(&self, input: &EncoderInput, pooling: Pooling) -> Result<Tensor> {
    let (hidden, mask, counts) = self.encode(input)?;
    let lengths = if pooling == Pooling::LastToken {
      input.lengths
    } else {
      &counts
    };
    crate::pooling::pool(pooling, &hidden, &mask, lengths)
  }

  fn hidden_size(&self) -> usize {
    self.encoder.hidden_size()
  }

  fn max_position_embeddings(&self) -> usize {
    self.encoder.max_position_embeddings()
  }

  fn weights_dtype(&self) -> DType {
    self.encoder.weights_dtype()
  }
}
