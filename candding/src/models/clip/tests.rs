use candle_core::DType;
use candle_core::Device;
use candle_core::Tensor;
use candle_nn::VarBuilder;
use candle_nn::VarMap;
use serde_json::json;

use super::ClipTextModel;
use super::ClipVisionModel;
use super::config::ClipConfig;
use crate::Pooling;
use crate::layers::activation::Activation;
use crate::models::Encoder;
use crate::models::EncoderInput;

#[test]
fn sparse_configs_supply_the_vit_b32_defaults() {
  let parse = || {
    serde_json::from_str::<ClipConfig>(r#"{"text_config":{"eos_token_id":2},"vision_config":{}}"#)
      .unwrap()
  };
  assert_eq!(parse().projection_dim, 512);
  let text = parse().text();
  assert_eq!(
    (
      text.vocab_size,
      text.max_position_embeddings,
      text.eos_token_id
    ),
    (49408, 77, 2)
  );
  assert_eq!(
    (
      text.hidden_size,
      text.intermediate_size,
      text.num_attention_heads
    ),
    (512, 2048, 8)
  );
  let vision = parse().vision();
  assert_eq!(
    (vision.image_size, vision.patch_size, vision.num_channels),
    (224, 32, 3)
  );
  assert_eq!(
    (
      vision.hidden_size,
      vision.intermediate_size,
      vision.num_attention_heads
    ),
    (768, 3072, 12)
  );
  for layers in [text.layers, vision.layers] {
    assert_eq!(layers.num_hidden_layers, 12);
    assert_eq!(layers.hidden_act, Activation::QuickGelu);
    assert_eq!(layers.layer_norm_eps, 1e-5);
  }
}

#[test]
fn old_config_dict_overrides_the_new_field_with_its_own_defaults() {
  let config: ClipConfig = serde_json::from_str(
    r#"{
    "text_config": {"eos_token_id": 2, "hidden_size": 1024},
    "text_config_dict": {"hidden_size": 64},
    "vision_config_dict": null
  }"#,
  )
  .unwrap();
  let text = config.text();
  assert_eq!((text.hidden_size, text.eos_token_id), (64, 49407));
}

fn config(eos: u32) -> String {
  json!({
    "projection_dim": 5,
    "text_config": {
      "hidden_size": 8, "num_attention_heads": 2, "num_hidden_layers": 1,
      "intermediate_size": 13, "vocab_size": 10, "max_position_embeddings": 8, "eos_token_id": eos
    },
    "vision_config": {
      "hidden_size": 12, "num_attention_heads": 3, "num_hidden_layers": 1,
      "intermediate_size": 17, "image_size": 4, "patch_size": 2
    }
  })
  .to_string()
}

// Transformers 4.48 CLIPModel produced the expected values with each named parameter set by this formula.
fn set_reference_weights(vars: &VarMap) {
  for (name, var) in vars.data().lock().unwrap().iter() {
    let phase = name
      .bytes()
      .fold(0usize, |n, b| (n * 31 + usize::from(b)) % 251);
    let norm = f32::from(name.contains("norm") && name.ends_with(".weight"));
    let values: Vec<_> = (0..var.elem_count())
      .map(|i| (((i + 1) * (3 * i + phase)) % 251) as f32 / 256.0 - 0.5 + norm)
      .collect();
    var
      .set(&Tensor::from_vec(values, var.shape(), &Device::Cpu).unwrap())
      .unwrap();
  }
}

fn assert_close(actual: Tensor, expected: &[f32]) {
  let values = actual.flatten_all().unwrap().to_vec1::<f32>().unwrap();
  assert_eq!(values.len(), expected.len());
  for (a, b) in values.iter().zip(expected) {
    assert!((a - b).abs() < 2e-5, "{values:?} vs {expected:?}");
  }
}

fn text_model(eos: u32) -> ClipTextModel {
  let vars = VarMap::new();
  let model = ClipTextModel::load(
    &config(eos),
    VarBuilder::from_varmap(&vars, DType::F32, &Device::Cpu),
  )
  .unwrap();
  set_reference_weights(&vars);
  model
}

#[test]
fn text_matches_transformers_at_real_and_padded_positions_and_projects_the_first_eos() {
  let ids = Tensor::new(&[[1u32, 9, 6, 9, 9, 9], [1, 3, 7, 6, 6, 9]], &Device::Cpu).unwrap();
  let mask = Tensor::new(&[[1u32, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], &Device::Cpu).unwrap();
  let input = EncoderInput {
    input_ids: &ids,
    attention_mask: &mask,
    token_type_ids: &ids.zeros_like().unwrap(),
    lengths: &[4, 6],
  };
  let model = text_model(2);
  assert_eq!(
    (
      model.hidden_size(),
      model.output_size(),
      model.max_position_embeddings()
    ),
    (8, 5, 8)
  );
  let hidden = model.forward(&input).unwrap();
  assert_eq!(hidden.dims(), &[2, 6, 8]);
  assert_close(
    hidden.get(1).unwrap().get(0).unwrap(),
    &[
      -0.946342, -0.916593, -0.205241, 2.105882, 1.196711, -0.565978, -0.495279, 0.488441,
    ],
  );
  assert_close(
    hidden.get(0).unwrap().get(5).unwrap(),
    &[
      0.734349, -1.215393, 0.593274, 1.087338, 0.917509, -0.553325, -0.201655, -2.330854,
    ],
  );
  assert_close(
    model.forward_pooled(&input, Pooling::Eos).unwrap(),
    &[
      1.000912, -0.132718, -1.063832, -0.390425, -0.168485, 1.42462, -0.644403, -0.267692,
      -0.792050, 0.129093,
    ],
  );
  assert_close(
    text_model(6).forward_pooled(&input, Pooling::Eos).unwrap(),
    &[
      1.682417, -0.698823, -0.319584, -1.548825, 0.529734, 0.997730, 0.590336, -0.701798,
      -0.265765, 0.993786,
    ],
  );
  assert_close(
    model
      .forward_pooled(&input, Pooling::Cls)
      .unwrap()
      .get(0)
      .unwrap(),
    &[0.926640, 0.786845, -1.791293, -0.508026, -0.054788],
  );
  let no_eos = text_model(10);
  assert_close(
    no_eos.forward_pooled(&input, Pooling::Eos).unwrap(),
    &no_eos
      .forward_pooled(&input, Pooling::Cls)
      .unwrap()
      .flatten_all()
      .unwrap()
      .to_vec1::<f32>()
      .unwrap(),
  );
}

#[test]
fn batched_image_features_match_transformers_after_the_visual_projection() {
  let vars = VarMap::new();
  let model = ClipVisionModel::load(
    &config(2),
    VarBuilder::from_varmap(&vars, DType::F32, &Device::Cpu),
  )
  .unwrap();
  set_reference_weights(&vars);
  let pixels: Vec<_> = (0..96)
    .map(|i| (((i * 11 + 3) % 43) as f32 - 21.0) / 16.0)
    .collect();
  let pixels = Tensor::from_vec(pixels, (2, 3, 4, 4), &Device::Cpu).unwrap();
  assert_eq!(
    (model.dim(), model.image_size(), model.weights_dtype()),
    (5, 4, DType::F32)
  );
  assert_close(
    model.forward(&pixels).unwrap(),
    &[
      -1.94781, -0.122627, 0.323120, -0.981825, 0.418196, -2.004831, 0.249528, 0.819166, -0.701822,
      0.919431,
    ],
  );
  assert!(model.forward(&pixels.narrow(2, 0, 3).unwrap()).is_err());
}
