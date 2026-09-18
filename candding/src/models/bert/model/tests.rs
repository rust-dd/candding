use candle_core::DType;
use candle_core::Device;
use candle_nn::VarMap;

use super::*;
use crate::layers::activation::Activation;

fn tiny_config() -> BertConfig {
  BertConfig {
    vocab_size: 32,
    hidden_size: 16,
    num_hidden_layers: 2,
    num_attention_heads: 2,
    intermediate_size: 32,
    hidden_act: Activation::Gelu,
    max_position_embeddings: 16,
    type_vocab_size: 2,
    layer_norm_eps: 1e-12,
  }
}

/// Randomly initialised weights are enough for shape and masking invariants.
fn tiny_model() -> BertModel {
  let varmap = VarMap::new();
  let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
  BertModel::load(tiny_config(), vb).unwrap()
}

fn run(model: &BertModel, rows: &[Vec<u32>]) -> Vec<Vec<Vec<f32>>> {
  let seq = rows.iter().map(Vec::len).max().unwrap();
  let mut ids = Vec::new();
  let mut mask = Vec::new();
  for row in rows {
    ids.extend(
      row
        .iter()
        .copied()
        .chain(std::iter::repeat_n(0, seq - row.len())),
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

fn max_diff(a: &Tensor, b: &Tensor) -> f32 {
  (a - b)
    .unwrap()
    .abs()
    .unwrap()
    .flatten_all()
    .unwrap()
    .max(0)
    .unwrap()
    .to_scalar::<f32>()
    .unwrap()
}

#[test]
fn output_has_hidden_size_per_token() {
  let model = tiny_model();
  let out = run(&model, &[vec![2, 5, 7, 3]]);
  assert_eq!((out.len(), out[0].len(), out[0][0].len()), (1, 4, 16));
  assert_eq!(model.hidden_size(), 16);
  assert_eq!(model.max_position_embeddings(), 16);
}

#[test]
fn padding_does_not_change_real_tokens() {
  let model = tiny_model();
  let alone = run(&model, &[vec![2, 9, 3]]);
  let batched = run(&model, &[vec![2, 5, 7, 8, 3], vec![2, 9, 3]]);
  for (pos, token) in alone[0].iter().enumerate() {
    for (a, b) in token.iter().zip(&batched[1][pos]) {
      assert!((a - b).abs() < 1e-5, "position {pos}: {a} vs {b}");
    }
  }
}

/// `forward_with_attention` must return the *last* layer's attention weights, not some other layer's. This
/// replays the same two-layer forward pass by hand — layer 0's plain `forward`, then layer 1's
/// `forward_with_weights` — to get an independently computed "last layer" answer, and separately reads layer 0's
/// own attention weights to get an independently computed "first layer" answer. The method's result must match
/// the former and, so this test can actually tell the two apart, must genuinely differ from the latter: with
/// distinct random weights per layer, layer 0 attends over raw embeddings and layer 1 attends over layer 0's
/// already-transformed output, so the two rows of weights are not expected to coincide.
#[test]
fn forward_with_attention_returns_the_last_layers_weights() {
  let model = tiny_model();
  let input_ids = Tensor::from_vec(vec![2u32, 5, 7, 3], (1, 4), &Device::Cpu).unwrap();
  let attention_mask = Tensor::from_vec(vec![1u32; 4], (1, 4), &Device::Cpu).unwrap();
  let token_type_ids = input_ids.zeros_like().unwrap();
  let lengths = [4usize];
  let input = EncoderInput {
    input_ids: &input_ids,
    attention_mask: &attention_mask,
    token_type_ids: &token_type_ids,
    lengths: &lengths,
  };

  let (hidden, weights) = model.forward_with_attention(&input).unwrap();

  let embedded = model
    .embeddings
    .forward(&input_ids, &token_type_ids)
    .unwrap();
  let mask = AttentionMask::padding(
    &attention_mask,
    &lengths,
    model.config.num_attention_heads,
    model.config.head_dim(),
    embedded.dtype(),
  )
  .unwrap();
  let (_, first_layer_weights) = model.layers[0]
    .forward_with_weights(&embedded, &mask)
    .unwrap();
  let after_first = model.layers[0].forward(&embedded, &mask).unwrap();
  let (expected_hidden, last_layer_weights) = model.layers[1]
    .forward_with_weights(&after_first, &mask)
    .unwrap();

  assert!(
    max_diff(&hidden, &expected_hidden) < 1e-6,
    "hidden states must match a hand-replayed forward pass"
  );
  assert!(
    max_diff(&weights, &last_layer_weights) < 1e-6,
    "returned weights must match the last layer's own"
  );
  assert!(
    max_diff(&weights, &first_layer_weights) > 1e-3,
    "the two layers' attention must genuinely differ for this test to distinguish last from first"
  );
}
