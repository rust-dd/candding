//! Model families implementing the `Encoder` trait.

pub mod bert;
pub mod gemma3;
pub mod gte_new;
pub mod jina_bert;
pub mod modernbert;
pub mod mpnet;
pub mod nomic_bert;
pub mod qwen3;
pub mod xlm_roberta;

use candle_core::Tensor;
use candle_nn::VarBuilder;

use crate::error::CanddingError;
use crate::error::Result;

/// One padded batch; every tensor is `(batch, seq)` in `u32`. `lengths` holds one real-token count per row of
/// `input_ids`, which right padding makes the index of the last real token plus one; the mask builders assert it.
pub struct EncoderInput<'a> {
  pub input_ids: &'a Tensor,
  pub attention_mask: &'a Tensor,
  pub token_type_ids: &'a Tensor,
  pub lengths: &'a [usize],
}

/// A family produces per-token hidden states; pooling happens outside.
pub trait Encoder: Send + Sync {
  fn forward(&self, input: &EncoderInput) -> Result<Tensor>;
  fn hidden_size(&self) -> usize;
  fn max_position_embeddings(&self) -> usize;
}

pub fn load_encoder(
  model_type: &str,
  config_json: &str,
  vb: VarBuilder,
) -> Result<Box<dyn Encoder>> {
  match model_type {
    "bert" => Ok(Box::new(bert::BertModel::load(
      serde_json::from_str(config_json)?,
      vb,
    )?)),
    "qwen3" => Ok(Box::new(qwen3::Qwen3Model::load(
      serde_json::from_str(config_json)?,
      vb,
    )?)),
    "gemma3_text" => Ok(Box::new(gemma3::Gemma3Model::load(
      serde_json::from_str(config_json)?,
      vb,
    )?)),
    "jina_bert" => Ok(Box::new(jina_bert::JinaBertModel::load(
      serde_json::from_str(config_json)?,
      vb,
    )?)),
    "modernbert" => Ok(Box::new(modernbert::ModernBertModel::load(
      serde_json::from_str(config_json)?,
      vb,
    )?)),
    "mpnet" => Ok(Box::new(mpnet::MPNetModel::load(
      serde_json::from_str(config_json)?,
      vb,
    )?)),
    "new" => Ok(Box::new(gte_new::GteNewModel::load(
      serde_json::from_str(config_json)?,
      vb,
    )?)),
    "nomic_bert" => Ok(Box::new(nomic_bert::NomicBertModel::load(
      serde_json::from_str(config_json)?,
      vb,
    )?)),
    "xlm-roberta" => Ok(Box::new(xlm_roberta::XlmRobertaModel::load(
      serde_json::from_str(config_json)?,
      vb,
    )?)),
    other => Err(CanddingError::UnsupportedArchitecture(other.to_string())),
  }
}
