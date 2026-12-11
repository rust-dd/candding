use candle_core::DType;
use candle_core::Device;
use candle_core::Tensor;
use candle_nn::VarBuilder;
use candle_nn::VarMap;

use super::ColPaliModel;
use crate::models::EncoderInput;

const TINY: &str = r#"{
  "model_type":"paligemma", "image_token_index":21, "projection_dim":12,
  "text_config":{"model_type":"gemma","vocab_size":24,"hidden_size":12,"num_hidden_layers":2,
    "intermediate_size":19,"num_attention_heads":4,"num_key_value_heads":2,
    "head_dim":4,"max_position_embeddings":32},
  "vision_config":{"model_type":"siglip_vision_model","hidden_size":8,"num_hidden_layers":2,
    "intermediate_size":15,"num_attention_heads":2,"image_size":4,"patch_size":2}
}"#;

// colpali-engine 0.3.5 / transformers 4.46.1 produced these values in F32 eager attention
// with each named parameter set using the same integer formula.
fn tiny_model(device: &Device) -> ColPaliModel {
  let vars = VarMap::new();
  let vb = VarBuilder::from_varmap(&vars, DType::F32, device);
  ColPaliModel::load(TINY, vb.clone()).unwrap();
  for (name, var) in vars.data().lock().unwrap().iter() {
    let phase = name
      .bytes()
      .fold(0usize, |n, b| (n * 31 + usize::from(b)) % 251);
    let offset = f32::from(
      name.starts_with("model.vision_tower") && name.contains("norm") && name.ends_with(".weight"),
    );
    let values: Vec<_> = (0..var.elem_count())
      .map(|i| {
        let residue = ((i + 1) * (i * 3 + phase) + 11 * phase) % 251;
        (residue as f32 - 125.) / 256. + offset
      })
      .collect();
    var
      .set(&Tensor::from_vec(values, var.shape(), device).unwrap())
      .unwrap();
  }
  // Gemma's RMSNorm materializes (1 + weight) at load.
  ColPaliModel::load(TINY, vb).unwrap()
}

fn compare_rows(output: Tensor, expected: &[[f32; 4]]) {
  let (batch, seq, dim) = output.dims3().unwrap();
  assert_eq!(dim, 128);
  assert_eq!(batch * seq, expected.len());
  let rows = output
    .reshape((batch * seq, dim))
    .unwrap()
    .to_vec2::<f32>()
    .unwrap();
  for (index, (got, want)) in rows.iter().zip(expected).enumerate() {
    for (column, expected) in [0, 9, 55, 127].into_iter().zip(want) {
      assert!(
        (got[column] - expected).abs() < 2e-5,
        "row {index} column {column}: {} vs {expected}",
        got[column]
      );
    }
    let squared_norm: f32 = got.iter().map(|x| x * x).sum();
    let target = f32::from(want != &[0.; 4]);
    assert!((squared_norm - target).abs() < 2e-5);
  }
}

#[test]
fn queries_match_the_reference_with_attended_pad_ids_and_batch_padding() {
  check_queries(&Device::Cpu);
}

fn check_queries(device: &Device) {
  let model = tiny_model(device);
  assert_eq!(
    (
      model.image_size(),
      model.image_seq_len(),
      model.image_token_id()
    ),
    (4, 4, 21)
  );
  assert_eq!(
    (
      model.dim(),
      model.max_position_embeddings(),
      model.weights_dtype()
    ),
    (128, 32, DType::F32)
  );
  let ids = Tensor::new(&[[2u32, 5, 0, 9, 10], [2, 11, 0, 0, 0]], device).unwrap();
  let mask = Tensor::new(&[[1u32, 1, 1, 1, 1], [1, 1, 1, 0, 0]], device).unwrap();
  let input = EncoderInput {
    input_ids: &ids,
    attention_mask: &mask,
    token_type_ids: &ids.zeros_like().unwrap(),
    lengths: &[5, 3],
  };
  compare_rows(
    model.query(&input).unwrap(),
    &[
      [0.010057, -0.017913, -0.124438, 0.075014],
      [0.061719, -0.123609, -0.134318, -0.025164],
      [-0.088917, 0.031356, -0.143144, -0.098850],
      [-0.141213, 0.132899, -0.185025, 0.021012],
      [0.073993, -0.055440, -0.143215, 0.074014],
      [0.104672, -0.056033, -0.133337, 0.164028],
      [0.271855, -0.021001, 0.032183, 0.128712],
      [0.016305, 0.083103, -0.174350, 0.023942],
      [0.; 4],
      [0.; 4],
    ],
  );
}

#[test]
fn pages_match_the_reference_through_siglip_gemma_and_the_retrieval_head() {
  check_pages(&Device::Cpu);
}

fn check_pages(device: &Device) {
  let model = tiny_model(device);
  let ids = Tensor::new(
    &[[21u32, 21, 21, 21, 2, 7, 5], [2, 21, 7, 21, 21, 21, 0]],
    device,
  )
  .unwrap();
  let mask = Tensor::new(&[[1u32, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 0]], device).unwrap();
  let pixels: Vec<_> = (0..96)
    .map(|i| (((i * 19 + 3) % 67) as f32 - 33.) / 32.)
    .collect();
  let pixels = Tensor::from_vec(pixels, (2, 3, 4, 4), device).unwrap();
  let input = EncoderInput {
    input_ids: &ids,
    attention_mask: &mask,
    token_type_ids: &ids.zeros_like().unwrap(),
    lengths: &[7, 6],
  };
  compare_rows(
    model.page(&input, &pixels).unwrap(),
    &[
      [0.121729, 0.055364, 0.046922, 0.023227],
      [0.128937, 0.068491, 0.005331, 0.049636],
      [-0.116630, 0.125358, -0.119265, -0.024886],
      [-0.123516, 0.084021, -0.125348, -0.068241],
      [0.015652, -0.002905, -0.126653, 0.061921],
      [-0.071831, 0.097506, -0.109948, -0.025923],
      [-0.000818, -0.106889, -0.130637, -0.049422],
      [0.004760, -0.053881, -0.217570, 0.110076],
      [-0.154495, 0.079872, -0.234280, -0.029280],
      [-0.025927, 0.064961, -0.165629, -0.042147],
      [-0.106815, 0.095061, -0.249476, 0.044703],
      [-0.147351, 0.040677, -0.188178, -0.039852],
      [-0.041478, 0.031785, -0.185430, 0.065806],
      [0.; 4],
    ],
  );
}

#[test]
#[cfg_attr(not(feature = "metal"), ignore = "requires a Metal device")]
fn tiny_queries_and_pages_match_the_reference_on_metal() {
  let device = crate::device::metal(0).unwrap();
  check_queries(&device);
  check_pages(&device);
}

#[test]
fn image_token_counts_are_checked_per_page() {
  let model = tiny_model(&Device::Cpu);
  let ids = Tensor::new(&[[21u32, 21, 21, 2, 3], [21, 21, 21, 21, 21]], &Device::Cpu).unwrap();
  let input = EncoderInput {
    input_ids: &ids,
    attention_mask: &ids.ones_like().unwrap(),
    token_type_ids: &ids.zeros_like().unwrap(),
    lengths: &[5, 5],
  };
  let pixels = Tensor::zeros((2, 3, 4, 4), DType::F32, &Device::Cpu).unwrap();
  let error = model.page(&input, &pixels).unwrap_err();
  assert!(
    error
      .to_string()
      .contains("page 0 contains 3 image tokens, expected 4"),
    "{error}"
  );
}

#[test]
fn half_stored_language_weights_compute_the_same_query_and_page_as_f32() {
  let vars = VarMap::new();
  let device = Device::Cpu;
  let vb = VarBuilder::from_varmap(&vars, DType::F16, &device);
  let mixed = ColPaliModel::load_with_compute_dtype(TINY, vb, DType::F32).unwrap();
  assert_eq!(mixed.weights_dtype(), DType::F16);
  assert_eq!(mixed.pixel_dtype(), DType::F32);
  assert_eq!(mixed.compute_dtype(), DType::F32);

  let params = vars.data().lock().unwrap();
  let weights = params
    .iter()
    .map(|(name, var)| {
      let expected = if name.starts_with("model.language_model.") {
        DType::F16
      } else {
        DType::F32
      };
      assert_eq!(var.dtype(), expected, "{name}");
      (name.clone(), var.detach().to_dtype(DType::F32).unwrap())
    })
    .collect();
  let full =
    ColPaliModel::load(TINY, VarBuilder::from_tensors(weights, DType::F32, &device)).unwrap();
  let ids = Tensor::new(&[[21u32, 21, 21, 21, 2, 7]], &device).unwrap();
  let input = EncoderInput {
    input_ids: &ids,
    attention_mask: &ids.ones_like().unwrap(),
    token_type_ids: &ids.zeros_like().unwrap(),
    lengths: &[6],
  };
  let pixels = Tensor::arange(0f32, 48., &device)
    .unwrap()
    .reshape((1, 3, 4, 4))
    .unwrap();
  for (got, want) in [
    (mixed.query(&input).unwrap(), full.query(&input).unwrap()),
    (
      mixed.page(&input, &pixels).unwrap(),
      full.page(&input, &pixels).unwrap(),
    ),
  ] {
    assert_eq!(got.dtype(), DType::F32);
    let max = (got - want)
      .unwrap()
      .abs()
      .unwrap()
      .max_all()
      .unwrap()
      .to_scalar::<f32>()
      .unwrap();
    assert!(max < 1e-6, "max absolute error {max}");
  }
}
