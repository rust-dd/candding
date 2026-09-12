use candle_core::DType;
use candle_core::Device;
use candle_core::Shape;
use candle_nn::Init;
use candle_nn::VarMap;

use super::*;

fn tiny_config() -> JinaBertConfig {
  JinaBertConfig {
    vocab_size: 32,
    hidden_size: 16,
    num_hidden_layers: 2,
    num_attention_heads: 4,
    intermediate_size: 32,
    type_vocab_size: 2,
    layer_norm_eps: 1e-12,
    max_position_embeddings: 8192,
    position_embedding_type: "alibi".to_string(),
    feed_forward_type: "geglu".to_string(),
  }
}

/// Puts one tensor in the map before the `VarBuilder` is built, which is the only way a fixture can decide what
/// the load will find.
fn touch(varmap: &VarMap, name: &str, shape: impl Into<Shape>, init: Init) {
  varmap
    .get(shape, name, init, DType::F32, &Device::Cpu)
    .unwrap();
}

/// A tiny model of any of the three block shapes. `VarBuilder::from_varmap`'s `contains_tensor` answers from what
/// the `VarMap` already holds, and a `VarMap` starts empty and fills lazily as tensors are requested — so a tiny
/// model built from a fresh one always probes the base shape. A variant tiny model has to put its marker in the
/// map first; every other tensor the load requests is then created on demand exactly as before.
///
/// The fused feed-forward matrix is seeded explicitly, under whichever of the two names the shape reads it by,
/// because `VarBuilder::get` initializes to zeros where `linear` and `embedding` randomize. Left at zero the gated
/// block contributes nothing but its down projection's bias, and every invariant below would then be measured on a
/// model with no feed-forward at all: swapping the gated halves or replacing the activation would move nothing.
fn tiny_model_with(varmap: &VarMap, qk_norm: bool, split_norms: bool) -> JinaBertModel {
  let config = tiny_config();
  if qk_norm {
    touch(
      varmap,
      "encoder.layer.0.attention.self.layer_norm_q.weight",
      config.hidden_size,
      Init::Const(1.0),
    );
  }
  if split_norms {
    touch(
      varmap,
      "encoder.layer.0.layer_norm_1.weight",
      config.hidden_size,
      Init::Const(1.0),
    );
  }
  let fused = match split_norms {
    true => "mlp.up_gated_layer",
    false => "mlp.gated_layers",
  };
  for layer in 0..config.num_hidden_layers {
    touch(
      varmap,
      &format!("encoder.layer.{layer}.{fused}.weight"),
      (2 * config.intermediate_size, config.hidden_size),
      candle_nn::init::DEFAULT_KAIMING_NORMAL,
    );
  }
  let vb = VarBuilder::from_varmap(varmap, DType::F32, &Device::Cpu);
  JinaBertModel::load(config, vb).unwrap()
}

/// Randomly initialised weights are enough for the shape, masking and positional invariants. The `VarMap` comes
/// back with the model so a test can overwrite one tensor in place; `VarMap::set_one` writes into the same
/// storage the `Embedding` holds, so a rewrite changes what the already-loaded model computes.
fn tiny_model() -> (VarMap, JinaBertModel) {
  let varmap = VarMap::new();
  let model = tiny_model_with(&varmap, false, false);
  (varmap, model)
}

/// The padding id is 0 for all six checkpoints — every one declares `"pad_token_id": 0` — so the rows pad with 0.
fn run(model: &JinaBertModel, rows: &[Vec<u32>]) -> Vec<Vec<Vec<f32>>> {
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

fn max_shift(a: &[Vec<Vec<f32>>], b: &[Vec<Vec<f32>>]) -> f32 {
  a.iter()
    .flatten()
    .flatten()
    .zip(b.iter().flatten().flatten())
    .map(|(x, y)| (x - y).abs())
    .fold(0.0, f32::max)
}

#[test]
fn output_has_hidden_size_per_token() {
  let (_varmap, model) = tiny_model();
  let out = run(&model, &[vec![3, 5, 7, 9]]);
  assert_eq!((out.len(), out[0].len(), out[0][0].len()), (1, 4, 16));
  assert_eq!(model.hidden_size(), 16);
  assert_eq!(
    model.max_position_embeddings(),
    8192,
    "the trained range and the memory cap, not a table height: ALiBi indexes nothing"
  );
}

#[test]
fn padding_does_not_change_real_tokens() {
  let (_varmap, model) = tiny_model();
  let alone = run(&model, &[vec![3, 9, 5]]);
  let batched = run(&model, &[vec![3, 5, 7, 8, 9], vec![3, 9, 5]]);
  for (pos, token) in alone[0].iter().enumerate() {
    for (a, b) in token.iter().zip(&batched[1][pos]) {
      assert!((a - b).abs() < 1e-5, "position {pos}: {a} vs {b}");
    }
  }
}

/// **The decisive test, and it needs no download.** JinaBERT has no position embeddings at all, so ALiBi is the
/// only thing in the model that is not permutation-equivariant: with the bias absent, permuting the input tokens
/// permutes the output rows and changes nothing else, to within floating-point reassociation of the softmax
/// sums, which is around 1e-6 here. Asserting that a permuted run is not the permutation of the straight one is a
/// one-line check that the bias actually reaches the scores, and it is strictly stronger than MPNet's
/// zero-the-table ablation because there is no table to zero.
///
/// The permutation has to be one ALiBi is not invariant under, and a row reversal is not one. The bias is
/// `-slope * |i - j|`, so `bias[n-1-i][n-1-j]` is `bias[i][j]` for every pair: a reversed input produces an
/// exactly reversed output whether or not the bias is added, and a test built on a reversal would fail on
/// correct code and stay failing under the ablation it means to catch. A transposition of two neighbours moves
/// `|i - j|` for every pair that touches either of them, which no symmetry of `abs` restores.
///
/// Dropping ALiBi costs a measured minimum cosine of 0.9423 on `small-en` and 0.9353 on `base-en` — high
/// enough to look like a rounding problem and far below the `F32_CPU` floor of 0.9999.
#[test]
fn permuting_two_tokens_is_not_a_permutation_of_the_output() {
  let (_varmap, model) = tiny_model();
  let straight = run(&model, &[vec![3, 5, 7, 9, 11, 13]]);
  let swapped = run(&model, &[vec![3, 7, 5, 9, 11, 13]]);
  let undone: Vec<Vec<f32>> = [0, 2, 1, 3, 4, 5]
    .into_iter()
    .map(|i| swapped[0][i].clone())
    .collect();
  let shift = max_shift(&[straight[0].clone()], &[undone]);
  assert!(
    shift > 1e-3,
    "alibi is the only positional signal, so exchanging two tokens merely exchanged their rows: max shift {shift}"
  );
}

/// The token-type table is real and is read for every token: `type_vocab_size` is 2, the table is in every one of
/// the six headers at `[2, hidden]`, and `JinaBertEmbeddings.forward` falls back to its registered all-zero
/// buffer when `token_type_ids` is `None`, so row 0 reaches every token of every single-sequence input. Dropping
/// the term costs a measured minimum cosine of 0.9333 on `small-en` and 0.9746 on `base-en`. Neither is near the
/// `F32_CPU` floor of 0.9999, but both leave finite unit-length vectors that only a golden run rejects. This
/// family is the one with no *position* table, not the one with no table.
#[test]
fn the_token_type_row_reaches_the_sum() {
  let (mut varmap, model) = tiny_model();
  let rows = [vec![3u32, 5, 7, 9]];
  let before = run(&model, &rows);
  let mut values = vec![0f32; 2 * 16];
  values[3] = 7.0;
  varmap
    .set_one(
      "embeddings.token_type_embeddings.weight",
      Tensor::from_vec(values, (2, 16), &Device::Cpu).unwrap(),
    )
    .unwrap();
  assert!(
    max_shift(&run(&model, &rows), &before) > 1e-3,
    "row 0 of the token type table is read for every token and must reach the sum"
  );
}

/// All three published block shapes load from the header alone and produce the same output shape. The probe is
/// the only thing that tells them apart: their configs differ only in which implementation repository `auto_map`
/// names, and candding never reads `auto_map`.
#[test]
fn every_block_shape_loads_from_the_header() {
  for (qk, split) in [(false, false), (true, false), (true, true)] {
    let varmap = VarMap::new();
    let model = tiny_model_with(&varmap, qk, split);
    let out = run(&model, &[vec![3, 5, 7, 9]]);
    assert_eq!(
      (out.len(), out[0].len(), out[0][0].len()),
      (1, 4, 16),
      "qk_norm={qk} split_norms={split}"
    );
  }
}

/// Both of `base-code`'s extra norms are load-bearing, and both mistakes are silent: the layer computes, the
/// shapes agree and the tensors are read either way, so only the output moves. What each one costs against the
/// reference is not stated, because `base-code` has no reference fixture yet and no such run has been made.
/// Zeroing a norm's weight collapses its output onto its bias, so a norm that is reached moves the result and one
/// that is skipped does not.
#[test]
fn both_split_norms_reach_the_output() {
  for name in ["layer_norm_1", "layer_norm_2"] {
    let mut varmap = VarMap::new();
    let model = tiny_model_with(&varmap, true, true);
    let rows = [vec![3u32, 5, 7, 9]];
    let before = run(&model, &rows);
    varmap
      .set_one(
        format!("encoder.layer.0.{name}.weight"),
        Tensor::zeros(16, DType::F32, &Device::Cpu).unwrap(),
      )
      .unwrap();
    assert!(
      max_shift(&run(&model, &rows), &before) > 1e-3,
      "{name} is loaded and never applied"
    );
  }
}

/// The QK norms are reached too, and only where the header says so: zeroing `layer_norm_q` moves a QK-norm
/// model's output and a base-shape model has no such tensor to zero.
#[test]
fn the_qk_norm_reaches_the_scores_only_where_the_header_has_it() {
  let mut varmap = VarMap::new();
  let model = tiny_model_with(&varmap, true, false);
  let rows = [vec![3u32, 5, 7, 9]];
  let before = run(&model, &rows);
  varmap
    .set_one(
      "encoder.layer.0.attention.self.layer_norm_q.weight",
      Tensor::zeros(16, DType::F32, &Device::Cpu).unwrap(),
    )
    .unwrap();
  assert!(
    max_shift(&run(&model, &rows), &before) > 1e-3,
    "layer_norm_q is not applied"
  );

  let base = VarMap::new();
  tiny_model_with(&base, false, false);
  assert!(
    !base
      .data()
      .lock()
      .unwrap()
      .contains_key("encoder.layer.0.attention.self.layer_norm_q.weight"),
    "the base shape must never request a QK norm"
  );
}

#[test]
fn an_unsupported_config_is_refused_at_load() {
  for (field, value) in [
    ("position_embedding_type", "absolute"),
    ("feed_forward_type", "reglu"),
  ] {
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
    let mut config = tiny_config();
    match field {
      "position_embedding_type" => config.position_embedding_type = value.to_string(),
      _ => config.feed_forward_type = value.to_string(),
    }
    assert!(
      matches!(
        JinaBertModel::load(config, vb).unwrap_err(),
        crate::error::CanddingError::UnsupportedArchitecture(_)
      ),
      "{field} = {value}"
    );
  }
}
