use std::collections::HashMap;

use candle_core::DType;
use candle_core::Device;
use candle_core::Tensor;
use candle_nn::VarBuilder;

use super::T5Config;
use super::T5EncoderModel;
use crate::layers::rms_norm::RmsNorm;
use crate::layers::rms_norm::RmsNormStyle;
use crate::models::Encoder;
use crate::models::EncoderInput;

const TINY: &str = r#"{
  "d_model": 2, "d_ff": 4, "d_kv": 3, "num_heads": 1, "num_layers": 1,
  "vocab_size": 3, "n_positions": 512, "relative_attention_num_buckets": 16
}"#;

fn model(token_key: &str) -> T5EncoderModel {
  let dev = &Device::Cpu;
  let zeros = |shape| Tensor::zeros(shape, DType::F32, dev).unwrap();
  let tokens = Tensor::new(&[[-30f32, 30.0], [1.0, 0.0], [0.0, 1.0]], dev).unwrap();
  let norm = Tensor::new(&[1f32, 1.0], dev).unwrap();
  let projection = Tensor::new(&[[1f32, 0.0], [0.0, 1.0], [0.0, 0.0]], dev).unwrap();
  let mut weights = HashMap::from([
    (token_key.to_owned(), tokens),
    ("encoder.final_layer_norm.weight".into(), norm.clone()),
  ]);
  let mut block = |name, weight| {
    weights.insert(format!("encoder.block.0.{name}.weight"), weight);
  };
  for name in [
    "layer.0.SelfAttention.q",
    "layer.0.SelfAttention.k",
    "layer.0.SelfAttention.v",
  ] {
    block(name, projection.clone());
  }
  block(
    "layer.0.SelfAttention.o",
    projection.t().unwrap().contiguous().unwrap(),
  );
  block(
    "layer.0.SelfAttention.relative_attention_bias",
    zeros((16, 1)),
  );
  block("layer.0.layer_norm", norm.clone());
  block("layer.1.layer_norm", norm);
  block("layer.1.DenseReluDense.wi", zeros((4, 2)));
  block("layer.1.DenseReluDense.wo", zeros((2, 4)));
  let vb = VarBuilder::from_tensors(weights, DType::F32, dev);
  T5EncoderModel::load(serde_json::from_str(TINY).unwrap(), vb).unwrap()
}

#[test]
fn both_tied_embedding_names_produce_unscaled_attention_and_ignore_padding() {
  let dev = &Device::Cpu;
  let ids = Tensor::new(&[[1u32, 2, 0], [2, 1, 1]], dev).unwrap();
  let mask = Tensor::new(&[[1u32, 1, 0], [1, 1, 1]], dev).unwrap();
  let input = EncoderInput {
    input_ids: &ids,
    attention_mask: &mask,
    token_type_ids: &ids,
    lengths: &[2, 3],
  };

  // The two visible values are orthogonal. Their self score is norm² and their cross score is zero.
  let norm = 1.0 / (0.5f32 + 1e-6).sqrt();
  let own = 1.0 / (1.0 + (-norm * norm).exp());
  let (x, y) = (1.0 + norm * own, norm * (1.0 - own));
  let rms = ((x * x + y * y) / 2.0 + 1e-6).sqrt();
  for key in ["encoder.embed_tokens.weight", "shared.weight"] {
    let model = model(key);
    assert_eq!(model.hidden_size(), 2);
    assert_eq!(model.max_position_embeddings(), 512);
    let out = model.forward(&input).unwrap().to_vec3::<f32>().unwrap();
    for (row, expected) in out[0].iter().zip([[x / rms, y / rms], [y / rms, x / rms]]) {
      for (value, wanted) in row.iter().zip(expected) {
        assert!((value - wanted).abs() < 1e-5, "{key}: {value} vs {wanted}");
      }
    }
  }
}

#[test]
fn a_gated_projection_is_refused_before_loading_weights() {
  let mut config: T5Config = serde_json::from_str(TINY).unwrap();
  config.feed_forward_proj = "gated-gelu".into();
  let vb = VarBuilder::zeros(DType::F32, &Device::Cpu);
  let error = T5EncoderModel::load(config, vb).err().unwrap();
  assert!(
    matches!(error, crate::CanddingError::UnsupportedArchitecture(name) if name.contains("gated-gelu"))
  );
}

#[test]
fn a_half_norm_accepts_an_f32_residual_outside_the_half_range() {
  let dev = &Device::Cpu;
  let vb = VarBuilder::from_tensors(
    HashMap::from([("weight".into(), Tensor::ones(2, DType::F16, dev).unwrap())]),
    DType::F16,
    dev,
  );
  let norm = RmsNorm::load(vb, 2, 1e-6, RmsNormStyle::Scale).unwrap();
  let residual = Tensor::new(&[[100_000f32, 0.0]], dev).unwrap();
  let out = norm.forward_in_weight_dtype(&residual).unwrap();
  assert_eq!(out.dtype(), DType::F16);
  let row = out.to_dtype(DType::F32).unwrap().to_vec2::<f32>().unwrap();
  assert!((row[0][0] - 2f32.sqrt()).abs() < 1e-3);
  assert_eq!(row[0][1], 0.0);
}

#[test]
fn the_memory_estimate_counts_the_fp32_output_projections_and_bias() {
  let dev = &Device::Cpu;
  let path = tempfile::tempdir().unwrap();
  let file = path.path().join("model.safetensors");
  let tensors = [
    ("encoder.block.0.layer.1.DenseReluDense.wo.weight", 6),
    (
      "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight",
      4,
    ),
    ("encoder.embed_tokens.weight", 3),
  ]
  .into_iter()
  .map(|(name, size)| {
    (
      name.to_owned(),
      Tensor::zeros(size, DType::F16, dev).unwrap(),
    )
  })
  .collect::<HashMap<_, _>>();
  candle_core::safetensors::save(&tensors, &file).unwrap();
  assert_eq!(
    super::resident_bytes(&file, DType::F16).unwrap(),
    (6 + 4) * 4 + 3 * 2
  );
  assert_eq!(
    super::resident_bytes(&file, DType::BF16).unwrap(),
    4 * 4 + (6 + 3) * 2
  );
}
