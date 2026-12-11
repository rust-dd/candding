//! mGTE's token classifier pools positive logits by decoded token text. The vendor's
//! `scripts/gte_embedding.py` leaves sparse magnitudes unchanged for scoring by dot product.

use std::collections::HashMap;
use std::path::Path;

use candle_core::DType;
use candle_core::Module;
use candle_nn::Linear;
use candle_nn::VarBuilder;
use serde::Deserialize;
use tokenizers::Tokenizer;

use crate::error::CanddingError;
use crate::error::Result;
use crate::models::Encoder;
use crate::models::EncoderInput;
use crate::models::SparseModel;
use crate::models::gte_new::GteNewModel;
use crate::sparse::SparseEmbedding;

/// Indices identify the smallest vocabulary id that decodes to the same string, so query and
/// passage dots match the model's string-keyed scores even when they use different token ids.
pub struct GteSparse {
  encoder: GteNewModel,
  classifier: Linear,
  indices: Vec<Option<u32>>,
  vocab_size: usize,
}

#[derive(Deserialize)]
struct HeadConfig {
  model_type: String,
  vocab_size: usize,
}

impl GteSparse {
  pub fn load(config_json: &str, vb: VarBuilder, tokenizer_path: &Path) -> Result<Self> {
    let config: HeadConfig = serde_json::from_str(config_json)?;
    let tokenizer = Tokenizer::from_file(tokenizer_path)
      .map_err(|error| CanddingError::Tokenizer(error.to_string()))?;
    let indices = decoded_indices(&tokenizer, config.vocab_size)?;
    let encoder = GteNewModel::load_checkpoint(&config.model_type, config_json, vb.clone())?;
    let classifier = candle_nn::linear(encoder.hidden_size(), 1, vb.pp("classifier"))?;
    Ok(Self {
      encoder,
      classifier,
      indices,
      vocab_size: config.vocab_size,
    })
  }
}

fn decoded_indices(tokenizer: &Tokenizer, vocab_size: usize) -> Result<Vec<Option<u32>>> {
  let mut dropped = Vec::new();
  for special in ["<s>", "</s>", "<pad>", "<unk>"] {
    let id = tokenizer.token_to_id(special).ok_or_else(|| {
      CanddingError::Tokenizer(format!("mGTE sparse tokenizer has no {special} token"))
    })?;
    dropped.push(id);
  }
  let mut ids: Vec<_> = tokenizer.get_vocab(true).into_values().collect();
  ids.sort_unstable();
  if let Some(&id) = ids.last()
    && id as usize >= vocab_size
  {
    return Err(CanddingError::Tokenizer(format!(
      "mGTE sparse token id {id} is outside the model vocabulary of {vocab_size}"
    )));
  }
  let mut indices = vec![None; ids.last().map_or(0, |id| *id as usize + 1)];
  let mut first = HashMap::new();
  for id in ids {
    if !dropped.contains(&id) {
      let text = tokenizer
        .decode(&[id], false)
        .map_err(|error| CanddingError::Tokenizer(error.to_string()))?;
      indices[id as usize] = Some(*first.entry(text).or_insert(id));
    }
  }
  Ok(indices)
}

fn pool_row(
  ids: &[u32],
  weights: &[f32],
  length: usize,
  indices: &[Option<u32>],
) -> SparseEmbedding {
  SparseEmbedding::from_pairs(
    ids
      .iter()
      .zip(weights)
      .take(length)
      .filter_map(|(&id, &weight)| {
        let index = indices.get(id as usize).copied().flatten()?;
        (weight > 0.0).then_some((index, weight))
      }),
  )
}

impl SparseModel for GteSparse {
  fn forward(&self, input: &EncoderInput) -> Result<Vec<SparseEmbedding>> {
    let hidden = self
      .encoder
      .forward_with_residual_dtype(input, DType::F32)?;
    let logits = self
      .classifier
      .forward(&hidden)?
      .squeeze(2)?
      .to_dtype(DType::F32)?;
    let weights = logits.to_vec2::<f32>()?;
    let ids = input.input_ids.to_vec2::<u32>()?;
    Ok(
      ids
        .iter()
        .zip(weights)
        .zip(input.lengths)
        .map(|((ids, weights), &length)| pool_row(ids, &weights, length, &self.indices))
        .collect(),
    )
  }

  fn vocab_size(&self) -> usize {
    self.vocab_size
  }

  fn max_position_embeddings(&self) -> usize {
    self.encoder.max_position_embeddings()
  }

  fn weights_dtype(&self) -> DType {
    self.encoder.weights_dtype()
  }
}

#[cfg(test)]
mod tests;
