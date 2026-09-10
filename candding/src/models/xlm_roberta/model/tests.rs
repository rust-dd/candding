use candle_core::DType;
use candle_core::Device;
use candle_nn::VarMap;

use super::*;
use crate::layers::activation::Activation;
use crate::models::bert::config::BertConfig;
use crate::models::xlm_roberta::embeddings::position_ids;

fn tiny_config() -> XlmRobertaConfig {
  XlmRobertaConfig {
    bert: BertConfig {
      vocab_size: 32,
      hidden_size: 16,
      num_hidden_layers: 2,
      num_attention_heads: 2,
      intermediate_size: 32,
      hidden_act: Activation::Gelu,
      max_position_embeddings: 16,
      type_vocab_size: 1,
      layer_norm_eps: 1e-5,
    },
    pad_token_id: 1,
    position_embedding_type: "absolute".to_string(),
  }
}

/// Randomly initialised weights are enough for the shape, masking and numbering invariants.
fn tiny_model() -> XlmRobertaModel {
  let varmap = VarMap::new();
  let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
  XlmRobertaModel::load(tiny_config(), vb).unwrap()
}

fn run(model: &XlmRobertaModel, rows: &[Vec<u32>]) -> Vec<Vec<Vec<f32>>> {
  let seq = rows.iter().map(Vec::len).max().unwrap();
  let mut ids = Vec::new();
  let mut mask = Vec::new();
  for row in rows {
    ids.extend(
      row
        .iter()
        .copied()
        .chain(std::iter::repeat_n(1, seq - row.len())),
    );
    mask
      .extend(std::iter::repeat_n(1u32, row.len()).chain(std::iter::repeat_n(0, seq - row.len())));
  }
  let input_ids = Tensor::from_vec(ids, (rows.len(), seq), &Device::Cpu).unwrap();
  let attention_mask = Tensor::from_vec(mask, (rows.len(), seq), &Device::Cpu).unwrap();
  let token_type_ids = input_ids.zeros_like().unwrap();
  let lengths: Vec<usize> = rows.iter().map(Vec::len).collect();
  let input = EncoderInput {
    input_ids: &input_ids,
    attention_mask: &attention_mask,
    token_type_ids: &token_type_ids,
    lengths: &lengths,
  };
  model.forward(&input).unwrap().to_vec3::<f32>().unwrap()
}

/// The first real token of every row sits at index 2, the last real token of an `n`-token row at `n + 1`, and
/// every padded column at 1.
#[test]
fn position_ids_start_at_the_pad_offset_and_fall_back_to_pad() {
  let ids = position_ids(&[3, 5], 5, 1, 2, &Device::Cpu)
    .unwrap()
    .to_vec2::<u32>()
    .unwrap();
  assert_eq!(ids, vec![vec![2, 3, 4, 1, 1], vec![2, 3, 4, 5, 6]]);
}

/// The closed form must agree with transformers' `(cumsum(mask) * mask) + pad` on every shape, not only on the
/// hand-written case.
#[test]
fn position_ids_match_the_cumsum_form() {
  let pad = 1u32;
  for lengths in [vec![0, 1, 7], vec![4, 4], vec![1], vec![6, 2, 5, 0]] {
    let seq = *lengths.iter().max().unwrap().max(&1);
    let ids = position_ids(&lengths, seq, pad, pad + 1, &Device::Cpu)
      .unwrap()
      .to_vec2::<u32>()
      .unwrap();
    for (row, &length) in lengths.iter().enumerate() {
      assert_eq!(ids[row].len(), seq, "row {row} width");
      let mut cumulative = 0u32;
      for (i, &value) in ids[row].iter().enumerate() {
        let visible = u32::from(i < length);
        cumulative += visible;
        assert_eq!(value, cumulative * visible + pad, "row {row} column {i}");
      }
    }
  }
}

#[test]
fn output_has_hidden_size_per_token() {
  let model = tiny_model();
  let out = run(&model, &[vec![0, 5, 7, 2]]);
  assert_eq!((out.len(), out[0].len(), out[0][0].len()), (1, 4, 16));
  assert_eq!(model.hidden_size(), 16);
  assert_eq!(model.max_position_embeddings(), 14);
}

/// A row of exactly `sequence_limit()` tokens numbers up to the last row of the position table. An offset that
/// drifted by one would index past it and fail here rather than return a quietly wrong vector.
#[test]
fn a_row_at_the_sequence_limit_still_indexes_the_table() {
  let model = tiny_model();
  let limit = model.max_position_embeddings();
  let out = run(&model, &[vec![0; limit]]);
  assert_eq!((out.len(), out[0].len()), (1, limit));
}

#[test]
fn padding_does_not_change_real_tokens() {
  let model = tiny_model();
  let alone = run(&model, &[vec![0, 9, 2]]);
  let batched = run(&model, &[vec![0, 5, 7, 8, 2], vec![0, 9, 2]]);
  for (pos, token) in alone[0].iter().enumerate() {
    for (a, b) in token.iter().zip(&batched[1][pos]) {
      assert!((a - b).abs() < 1e-5, "position {pos}: {a} vs {b}");
    }
  }
}

/// `type_vocab_size` is 1 for every XLM-RoBERTa checkpoint, so the token-type table has a single row and every id
/// is zero; the lookup still has to run, and a one-row table must not be a shape error.
#[test]
fn a_one_row_token_type_table_loads_and_runs() {
  let config = tiny_config();
  assert_eq!(config.bert.type_vocab_size, 1);
  let out = run(&tiny_model(), &[vec![0, 4, 2]]);
  assert_eq!(out[0].len(), 3);
}

#[test]
fn a_relative_position_scheme_is_refused_at_load() {
  let varmap = VarMap::new();
  let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
  let mut config = tiny_config();
  config.position_embedding_type = "relative_key".to_string();
  assert!(matches!(
    XlmRobertaModel::load(config, vb).unwrap_err(),
    crate::error::CanddingError::UnsupportedArchitecture(_)
  ));
}
