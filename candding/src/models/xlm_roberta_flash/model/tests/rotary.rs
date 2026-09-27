use std::collections::HashMap;

use candle_core::DType;
use candle_core::Device;
use candle_nn::VarBuilder;

use super::*;

fn zeros(shape: impl Into<candle_core::Shape>) -> Tensor {
  Tensor::zeros(shape, DType::F32, &Device::Cpu).unwrap()
}

/// Every tensor `XlmRobertaFlashModel::load` is expected to request for `config`, and nothing named `position`:
/// built by hand rather than from a real checkpoint, so the absence is a property of what this test constructs,
/// not an accident of what one file happens to publish.
fn tensor_map_without_a_position_table(config: &XlmRobertaFlashConfig) -> HashMap<String, Tensor> {
  let h = config.hidden_size;
  let inter = config.intermediate_size;
  let mut map = HashMap::new();
  map.insert(
    "embeddings.word_embeddings.weight".to_string(),
    zeros((config.vocab_size, h)),
  );
  map.insert(
    "embeddings.token_type_embeddings.weight".to_string(),
    zeros((config.type_vocab_size, h)),
  );
  map.insert("emb_ln.weight".to_string(), zeros(h));
  map.insert("emb_ln.bias".to_string(), zeros(h));
  for l in 0..config.num_hidden_layers {
    let p = format!("encoder.layers.{l}");
    map.insert(format!("{p}.mixer.Wqkv.weight"), zeros((3 * h, h)));
    map.insert(format!("{p}.mixer.Wqkv.bias"), zeros(3 * h));
    map.insert(format!("{p}.mixer.out_proj.weight"), zeros((h, h)));
    map.insert(format!("{p}.mixer.out_proj.bias"), zeros(h));
    map.insert(format!("{p}.norm1.weight"), zeros(h));
    map.insert(format!("{p}.norm1.bias"), zeros(h));
    map.insert(format!("{p}.mlp.fc1.weight"), zeros((inter, h)));
    map.insert(format!("{p}.mlp.fc1.bias"), zeros(inter));
    map.insert(format!("{p}.mlp.fc2.weight"), zeros((h, inter)));
    map.insert(format!("{p}.mlp.fc2.bias"), zeros(h));
    map.insert(format!("{p}.norm2.weight"), zeros(h));
    map.insert(format!("{p}.norm2.bias"), zeros(h));
  }
  map
}

/// Half of "rotary positions are applied rather than a table being read": the load path must never *ask for* a
/// position tensor. `VarBuilder::from_tensors` fails a `.get` for any name its map does not carry, so if the load
/// path looked up anything with "position" in its name, this would fail with a missing-tensor error instead of
/// succeeding — the fixture is asserted to carry no such name first, so a future edit to this test cannot weaken
/// it into passing by accident.
#[test]
fn loading_succeeds_from_tensors_that_include_no_position_table() {
  let config = tiny_config();
  let map = tensor_map_without_a_position_table(&config);
  assert!(
    !map.keys().any(|k| k.contains("position")),
    "fixture must not smuggle in the thing this test proves absent"
  );
  let vb = VarBuilder::from_tensors(map, DType::F32, &Device::Cpu);
  assert!(XlmRobertaFlashModel::load(config, vb, Some(PositionScheme::Rotary)).is_ok());
}

/// The other half: position information must actually reach the computation, not merely be absent from the load.
/// Token id 5 appears at both position 0 and position 1 of the same row with identical embedded content (the
/// embedding lookup depends only on the id, and both positions attend to the same two-token context under
/// `AttentionMask::none`-shaped full attention); with no position table and no other positional signal in this
/// family, only rotary rotating query and key by each position's own angle can make their two output vectors
/// differ. A model that built the rotary table but never called `RotaryEmbedding::apply` would pass the test
/// above and fail this one.
#[test]
fn rotary_positions_make_an_identical_token_diverge_by_position() {
  let (_varmap, model) = tiny_model();
  let out = run(&model, &[vec![5, 5, 9]]);
  let shift = max_shift(&[vec![out[0][0].clone()]], &[vec![out[0][1].clone()]]);
  assert!(
    shift > 1e-3,
    "token 5 at positions 0 and 1 produced the same output, so nothing is reading position: {shift}"
  );
}
