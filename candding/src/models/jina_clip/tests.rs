use candle_core::DType;
use candle_core::Device;
use candle_core::Shape;
use candle_core::Tensor;
use candle_nn::Init;
use candle_nn::VarBuilder;
use candle_nn::var_builder::SimpleBackend;
use serde_json::json;

use super::JinaTextModel;
use super::JinaVisionModel;
use crate::Pooling;
use crate::models::Encoder;
use crate::models::EncoderInput;
use crate::models::jina_bert::JinaBertConfig;

// Jina's published BertModel and EVAVisionTransformer produced the expected rows with this formula.
struct ReferenceWeights;

impl SimpleBackend for ReferenceWeights {
  fn get(
    &self,
    shape: Shape,
    name: &str,
    _: Init,
    dtype: DType,
    device: &Device,
  ) -> candle_core::Result<Tensor> {
    let phase = name
      .bytes()
      .fold(0usize, |n, b| (n * 31 + usize::from(b)) % 251);
    let norm =
      f32::from((name.contains("norm") || name.contains("_ln")) && name.ends_with(".weight"));
    let values = (0..shape.elem_count())
      .map(|i| (((i + 1) * (3 * i + phase)) % 251) as f32 / 256.0 - 0.5 + norm)
      .collect::<Vec<_>>();
    Tensor::from_vec(values, shape, device)?.to_dtype(dtype)
  }

  fn get_unchecked(&self, name: &str, _: DType, _: &Device) -> candle_core::Result<Tensor> {
    candle_core::bail!("test weight {name} requires a shape")
  }

  fn contains_tensor(&self, name: &str) -> bool {
    name.ends_with("mixer.Wqkv.weight")
  }
}

fn weights() -> VarBuilder<'static> {
  VarBuilder::from_backend(Box::new(ReferenceWeights), DType::F32, Device::Cpu)
}

fn assert_close(actual: Tensor, expected: &[f32]) {
  let actual = actual.flatten_all().unwrap().to_vec1::<f32>().unwrap();
  assert_eq!(actual.len(), expected.len());
  for (a, b) in actual.iter().zip(expected) {
    assert!((a - b).abs() < 2e-5, "{actual:?} vs {expected:?}");
  }
}

#[test]
fn fused_text_tower_matches_jina_with_an_interior_pad_and_a_right_padded_batch() {
  let model = JinaTextModel::from_backbone(
    JinaBertConfig {
      vocab_size: 16,
      hidden_size: 8,
      num_hidden_layers: 1,
      num_attention_heads: 2,
      intermediate_size: 12,
      type_vocab_size: 2,
      layer_norm_eps: 1e-12,
      max_position_embeddings: 8192,
      position_embedding_type: "alibi".into(),
      feed_forward_type: "geglu".into(),
    },
    weights(),
  )
  .unwrap();
  let ids = Tensor::new(&[[1u32, 0, 2, 3, 0], [4, 2, 6, 0, 0]], &Device::Cpu).unwrap();
  let mask = Tensor::new(&[[1u32, 1, 1, 1, 0], [1, 1, 1, 0, 0]], &Device::Cpu).unwrap();
  let input = EncoderInput {
    input_ids: &ids,
    attention_mask: &mask,
    token_type_ids: &ids.zeros_like().unwrap(),
    lengths: &[4, 3],
  };
  assert_close(
    model.forward_pooled(&input, Pooling::Mean).unwrap(),
    &[
      2.630451, 0.240197, 1.087441, -0.746633, 0.384306, -0.087802, -1.713114, -0.632452, 2.932887,
      -0.114176, 0.634261, 0.033966, 0.624874, -1.878612, -1.344645, -0.269016,
    ],
  );
  assert_close(
    model
      .forward(&input)
      .unwrap()
      .get(0)
      .unwrap()
      .get(1)
      .unwrap(),
    &[
      2.692344, 0.295086, 1.385697, -1.110925, 0.525207, -1.56979, -0.741472, -0.622589,
    ],
  );
}

#[test]
fn eva_rotary_attention_and_swiglu_match_jina_for_two_images() {
  let config = json!({
    "projection_dim": 8, "add_projections": false,
    "text_config": {"hf_model_name_or_path": "jinaai/jina-bert-flash-implementation", "embed_dim": 8, "pooler_type": "mean_pooler"},
    "vision_config": {"width": 8, "head_width": 4, "embed_dim": 8, "layers": 1, "image_size": 4,
      "patch_size": 2, "mlp_ratio": 1.5, "intp_freq": false, "pt_hw_seq_len": 2,
      "qkv_bias": true, "rope_embeddings": true, "subln": true, "naive_swiglu": true, "post_norm": false},
  });
  let model = JinaVisionModel::load(&config.to_string(), weights()).unwrap();
  let pixels: Vec<_> = (0..96).map(|i| (i % 19) as f32 / 7.0 - 1.0).collect();
  let pixels = Tensor::from_vec(pixels, (2, 3, 4, 4), &Device::Cpu).unwrap();
  assert_eq!((model.image_size(), model.dim()), (4, 8));
  assert_close(
    model.forward(&pixels).unwrap(),
    &[
      -0.530229, -0.727736, 0.752314, 0.073125, 0.598808, -0.358182, 0.370199, -1.064752, 0.177933,
      -1.605, 0.633630, -0.027500, 0.310268, -0.205263, 0.353941, 0.118598,
    ],
  );
}
