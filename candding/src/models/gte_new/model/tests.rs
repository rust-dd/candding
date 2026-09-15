//! The encoder as a whole: shape, padding invariance, rotary as the only positional signal, the token-type row's
//! effect and its absence at `type_vocab_size: 0`, the `new.` prefix probe, the missing final norm, the
//! configured length accessor, and `ensure_supported` reached from `load`.

use std::collections::HashMap;

use candle_core::DType;
use candle_core::Device;
use candle_core::Tensor;
use candle_nn::VarBuilder;
use candle_nn::VarMap;

use super::*;
use crate::layers::layer_norm::LayerNorm;
use crate::layers::mask::AttentionMask;
use crate::models::Encoder;
use crate::models::EncoderInput;
use crate::models::gte_new::RopeScaling;
use crate::models::gte_new::attention::GteNewAttention;
use crate::models::gte_new::embeddings::GteNewEmbeddings;
use crate::models::gte_new::layer::GteNewLayer;
use crate::models::gte_new::mlp::GteNewMlp;

fn tiny_config() -> GteNewConfig {
  GteNewConfig {
    hidden_size: 16,
    num_hidden_layers: 2,
    num_attention_heads: 4,
    intermediate_size: 32,
    vocab_size: 32,
    type_vocab_size: 1,
    hidden_act: "gelu".to_string(),
    layer_norm_type: "layer_norm".to_string(),
    layer_norm_eps: 1e-12,
    position_embedding_type: "rope".to_string(),
    rope_theta: 20_000.0,
    rope_scaling: Some(RopeScaling {
      factor: 8.0,
      r#type: "ntk".to_string(),
    }),
    max_position_embeddings: 64,
    pack_qkv: true,
    unpad_inputs: false,
    use_memory_efficient_attention: false,
  }
}

/// Every weight the tiny model needs comes through `linear`, `linear_no_bias`, `embedding` or `LayerNorm::load`,
/// each of which asks a fresh `VarMap` for its own default init and gets it whether or not a test pre-seeds the
/// entry, so nothing here needs seeding before `load`.
fn tiny_model() -> (VarMap, GteNewModel) {
  let varmap = VarMap::new();
  let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
  let model = GteNewModel::load(tiny_config(), vb).unwrap();
  (varmap, model)
}

/// The padding id is 0; the tiny 32-entry vocabulary makes any id fine to reuse for padding.
fn run(model: &GteNewModel, rows: &[Vec<u32>]) -> Vec<Vec<Vec<f32>>> {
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
}

#[test]
fn padding_does_not_change_real_tokens() {
  let (_varmap, model) = tiny_model();
  let alone = run(&model, &[vec![3, 9, 5]]);
  let batched = run(&model, &[vec![3, 5, 7, 8, 9], vec![3, 9, 5]]);
  for (pos, token) in alone[0].iter().enumerate() {
    for (a, b) in token.iter().zip(&batched[1][pos]) {
      assert!((a - b).abs() < 1e-4, "position {pos}: {a} vs {b}");
    }
  }
}

/// Rotary is the only positional signal in this family (there is no position table at all), so with it dropped
/// the network would be exactly reversal-equivariant. `σ(i) = L-1-i` preserves distance, so an unpadded row's
/// all-real mask is invariant under it at any length — the full-row-reversal form the previous milestone settled
/// on, rather than a two-token transposition, which the padding mask this family builds has no such general
/// guarantee against once it is actually materialized.
#[test]
fn reversing_the_row_is_not_a_reversal_of_the_output() {
  let (_varmap, model) = tiny_model();
  let tokens = vec![3u32, 5, 7, 9, 11, 13];
  let reversed: Vec<u32> = tokens.iter().rev().copied().collect();
  let straight = run(&model, &[tokens]);
  let reversed_out = run(&model, &[reversed]);
  let undone: Vec<Vec<f32>> = reversed_out[0].iter().rev().cloned().collect();
  let shift = max_shift(&[straight[0].clone()], &[undone]);
  assert!(
    shift > 1e-3,
    "rotary is the only positional signal, so reversing the row merely reversed its output rows: max shift {shift}"
  );
}

/// `GteNewEmbeddings::forward` reads row 0 of the token-type table unconditionally whenever the table exists;
/// overwriting that row after load must move the output, or the term is dead weight. `type_vocab_size: 0`
/// (en-v1.5's own value) must build no such tensor at all, so `load`'s `VarMap` never gains a
/// `token_type_embeddings.weight` entry.
#[test]
fn the_token_type_row_reaches_the_sum() {
  let (mut varmap, model) = tiny_model();
  let before = run(&model, &[vec![3, 5, 7, 9]]);
  varmap
    .set_one(
      "embeddings.token_type_embeddings.weight",
      Tensor::zeros((1, 16), DType::F32, &Device::Cpu).unwrap(),
    )
    .unwrap();
  let after = run(&model, &[vec![3, 5, 7, 9]]);
  let shift = max_shift(&[before[0].clone()], &[after[0].clone()]);
  assert!(
    shift > 1e-6,
    "zeroing the token-type row did not move the output: {shift}"
  );

  let mut config = tiny_config();
  config.type_vocab_size = 0;
  let empty_varmap = VarMap::new();
  let vb = VarBuilder::from_varmap(&empty_varmap, DType::F32, &Device::Cpu);
  GteNewModel::load(config, vb).unwrap();
  let data = empty_varmap.data().lock().unwrap();
  assert!(!data.contains_key("embeddings.token_type_embeddings.weight"));
}

/// Every tensor `GteNewModel::load` reads for `tiny_config()`, named as a checkpoint would under `prefix` (`""`
/// bare, `"new."` mGTE's own, anything else to prove a wrong prefix fails the load) — harvested from
/// `GteNewEmbeddings::load` and `GteNewLayer::load` directly, deliberately bypassing `GteNewModel::load` itself,
/// so this helper stays a fixed yardstick even when the prefix probe inside `GteNewModel::load` is the thing being
/// mutated, rather than a hand-kept list of eleven per-layer shapes that could drift from what `load` actually
/// reads.
fn all_tensors(prefix: &str) -> HashMap<String, Tensor> {
  let config = tiny_config();
  let varmap = VarMap::new();
  let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
  GteNewEmbeddings::load(&config, vb.clone()).unwrap();
  for i in 0..config.num_hidden_layers {
    GteNewLayer::load(&config, vb.pp(format!("encoder.layer.{i}"))).unwrap();
  }
  varmap
    .data()
    .lock()
    .unwrap()
    .iter()
    .map(|(name, var)| (format!("{prefix}{name}"), var.as_tensor().clone()))
    .collect()
}

/// `VarMap::get` auto-creates any missing name on first read, so a `VarMap`-backed `VarBuilder` can never fail a
/// `load` over a wrong prefix — only an exact-match backend does, the same `VarBuilder::from_tensors` the sibling
/// block files' own tests already use for `GteNewAttention`, `GteNewEmbeddings` and `GteNewMlp`.
#[test]
fn the_prefix_probe_finds_both_shapes() {
  let prefixed = VarBuilder::from_tensors(all_tensors("new."), DType::F32, &Device::Cpu);
  assert!(GteNewModel::load(tiny_config(), prefixed).is_ok());
  let bare = VarBuilder::from_tensors(all_tensors(""), DType::F32, &Device::Cpu);
  assert!(GteNewModel::load(tiny_config(), bare).is_ok());
  let wrong_prefix = VarBuilder::from_tensors(all_tensors("other."), DType::F32, &Device::Cpu);
  assert!(GteNewModel::load(tiny_config(), wrong_prefix).is_err());
}

/// This one hand run guards the whole one-layer forward together: the sublayer order (attention's residual
/// through `attn_ln`, then the mlp's residual through `mlp_ln`), both residuals, both norms, and the absence of
/// any norm after the last layer's own `mlp_ln` — `Encoder::forward` returns that layer's output straight. A
/// one-layer config keeps "the last layer" and "the only layer" the same tensor path, so the pieces below are
/// rebuilt from `GteNewAttention`, `GteNewMlp` and `LayerNorm` over the same `VarMap` `GteNewModel::load` used,
/// since `GteNewLayer`'s own fields are private to a sibling module. The two `set_one` overrides on `mlp_ln`'s
/// weight and bias are load-bearing, not decoration: a fresh, unseeded norm defaults to weight 1 and bias 0, and
/// re-normalizing an already-standardized signal through another such norm is a numerical no-op (the only change
/// is a factor of `1/sqrt(1+eps)`), so without the override a mistakenly appended extra final norm passes this
/// test unnoticed — deleting the two calls would silently drop that coverage. With a non-identity `mlp_ln`,
/// appending a second, default-identity norm after it changes the result measurably instead.
#[test]
fn the_forward_is_one_post_norm_block_with_no_final_norm() {
  let mut config = tiny_config();
  config.num_hidden_layers = 1;
  let mut varmap = VarMap::new();
  let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
  let model = GteNewModel::load(config.clone(), vb.clone()).unwrap();
  varmap
    .set_one(
      "encoder.layer.0.mlp_ln.weight",
      Tensor::new(&[2f32; 16], &Device::Cpu).unwrap(),
    )
    .unwrap();
  varmap
    .set_one(
      "encoder.layer.0.mlp_ln.bias",
      Tensor::new(&[1f32; 16], &Device::Cpu).unwrap(),
    )
    .unwrap();

  let ids = vec![3u32, 5, 7, 9];
  let out = run(&model, std::slice::from_ref(&ids));

  let input_ids = Tensor::from_vec(ids, (1, 4), &Device::Cpu).unwrap();
  let hidden = GteNewEmbeddings::load(&config, vb.clone())
    .unwrap()
    .forward(&input_ids)
    .unwrap();
  let mask = AttentionMask::padding(
    &Tensor::ones((1, 4), DType::U32, &Device::Cpu).unwrap(),
    &[4],
    config.num_attention_heads,
    config.head_dim(),
    DType::F32,
  )
  .unwrap();
  let layer_vb = vb.pp("encoder.layer.0");
  let attended = GteNewAttention::load(&config, layer_vb.clone())
    .unwrap()
    .forward(&hidden, &mask, model.rope())
    .unwrap();
  let normed = LayerNorm::load(layer_vb.pp("attn_ln"), 16, config.layer_norm_eps)
    .unwrap()
    .forward(&(attended + &hidden).unwrap())
    .unwrap();
  let projected = GteNewMlp::load(&config, layer_vb.clone())
    .unwrap()
    .forward(&normed)
    .unwrap();
  let expected = LayerNorm::load(layer_vb.pp("mlp_ln"), 16, config.layer_norm_eps)
    .unwrap()
    .forward(&(projected + &normed).unwrap())
    .unwrap()
    .to_vec3::<f32>()
    .unwrap();

  let shift = max_shift(&out, &expected);
  assert!(
    shift < 1e-4,
    "encoder output does not match a hand run ending at the last mlp_ln: {shift}"
  );
}

#[test]
fn the_length_is_the_configured_one() {
  let (_varmap, model) = tiny_model();
  assert_eq!(model.max_position_embeddings(), 64);
}

#[test]
fn an_unsupported_config_is_refused_at_load() {
  let varmap = VarMap::new();
  let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
  let mut config = tiny_config();
  config.unpad_inputs = true;
  assert!(matches!(
    GteNewModel::load(config, vb).unwrap_err(),
    crate::error::CanddingError::UnsupportedArchitecture(_)
  ));
}
