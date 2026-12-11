//! Checks the shipped Q8_0 file against llama.cpp and the original Sentence Transformers model.

mod support;

use std::fs;

use candding::CanddingError;
use candding::DType;
use candding::Device;
use candding::TextEmbedding;
use candding::hub::ModelSource;
use candding::hub::{self};
use candding::registry::WeightsFormat;
use serde::Deserialize;

#[derive(Deserialize)]
struct Metadata {
  revision: String,
  filename: String,
  fp32_model: String,
  fp32_revision: String,
}

fn compare(
  name: &str,
  values: &[Vec<f32>],
  q8: &[Vec<f32>],
  fp32: &[Vec<f32>],
  empty_query_alone: Option<(usize, &[f32])>,
) {
  assert_eq!(values.len(), q8.len());
  assert_eq!(values.len(), fp32.len());
  for (idx, ((got, reference), original)) in values.iter().zip(q8).zip(fp32).enumerate() {
    assert_eq!(
      (got.len(), reference.len(), original.len()),
      (1024, 1024, 1024)
    );
    assert!((support::norm(got) - 1.).abs() < 1e-4);
    let mut floor = 0.998;
    let mut ceiling = 0.015;
    let mut baseline = support::cosine(reference, original);
    let mut max_abs = support::max_abs_diff(reference, original);
    if let Some((_, single)) = empty_query_alone.filter(|(index, _)| *index == idx) {
      // llama.cpp's own single and packed forwards diverge most on the bare instruction.
      floor = support::cosine(single, reference) - 0.0005;
      ceiling = support::max_abs_diff(single, reference) + 0.002;
      baseline = baseline.min(support::cosine(single, original));
      max_abs = max_abs.max(support::max_abs_diff(single, original));
    }
    let cosine = support::cosine(got, reference);
    let difference = support::max_abs_diff(got, reference);
    assert!(
      cosine >= floor && difference <= ceiling,
      "{name}[{idx}] against Q8_0: cosine {cosine}, max abs {difference}"
    );
    let actual = support::cosine(got, original);
    assert!(
      actual >= baseline - 0.003 && support::max_abs_diff(got, original) <= max_abs + 0.01,
      "{name}[{idx}] against F32: cosine {actual}, Q8_0 {baseline}"
    );
  }
}

fn check_checkpoint(id: &str, dtype: DType) {
  let directory = support::fixture_dir(id);
  let meta: Metadata =
    serde_json::from_slice(&fs::read(directory.join("meta.json")).unwrap()).unwrap();
  let device = support::test_device();
  let builder = TextEmbedding::builder(id)
    .revision(&meta.revision)
    .dtype(dtype)
    .device(device.clone());
  if dtype != DType::F32 {
    assert!(matches!(
      builder.build().err(),
      Some(CanddingError::UnsupportedOnDevice { .. } | CanddingError::UnsupportedDtype { .. })
    ));
    return;
  }
  let model = builder.build().unwrap();
  assert_eq!(
    (model.dim(), model.max_length(), model.dtype()),
    (1024, 8192, DType::F32)
  );
  let cases = support::load_inputs();
  let texts: Vec<_> = cases.iter().map(|item| item.text.as_str()).collect();
  let tensors =
    candle_core::safetensors::load(directory.join("q8_0.safetensors"), &Device::Cpu).unwrap();
  let empty = texts.iter().position(|text| text.is_empty()).unwrap();
  let mut raw = tensors["raw"].to_vec2::<f32>().unwrap();
  if device.is_metal() {
    // Metal multiplies Q8_0 weights with float activations, while CPU quantizes activations too.
    raw[empty] = tensors["raw_eos_float"].to_vec1::<f32>().unwrap();
  }
  let query_empty_alone = tensors["query_empty_alone"].to_vec1::<f32>().unwrap();
  let query = tensors["query"].to_vec2::<f32>().unwrap();
  let upstream = support::load_reference(&meta.fp32_model);
  let original_meta: serde_json::Value = serde_json::from_slice(
    &fs::read(support::fixture_dir(&meta.fp32_model).join("meta.json")).unwrap(),
  )
  .unwrap();
  assert_eq!(original_meta["commit"], meta.fp32_revision);
  let counts = model.token_count(&texts).unwrap();
  for (item, count) in cases.iter().zip(counts) {
    match item.name.as_str() {
      "empty" => assert_eq!(Some(count), upstream.meta.empty_tokens),
      "long" => assert_eq!(Some(count), upstream.meta.long_tokens),
      _ => (),
    }
  }
  let embeddings = model.embed(&texts, Some(3)).unwrap();
  compare("raw", &embeddings, &raw, &upstream.raw, None);
  compare(
    "query",
    &model.query_embed(&texts, Some(3)).unwrap(),
    &query,
    &upstream.query,
    Some((empty, &query_empty_alone)),
  );
  let passage = model.passage_embed(&texts[..1], None).unwrap();
  assert!(support::cosine(&passage[0], &embeddings[0]) > 0.999);
  let truncated = model.embed_dim(&texts[..1], 64, None).unwrap();
  assert_eq!(truncated[0].len(), 64);
  assert!(support::cosine(&truncated[0], &embeddings[0][..64]) > 0.999);
  drop(model);

  let source = ModelSource::parse(id, &meta.revision);
  let file = hub::resolve(&source, WeightsFormat::Gguf)
    .unwrap()
    .join(meta.filename);
  let local = TextEmbedding::builder(file.to_str().unwrap())
    .device(device)
    .build()
    .unwrap();
  compare(
    "local GGUF file",
    &local.embed(&texts[..1], None).unwrap(),
    &raw[..1],
    &upstream.raw[..1],
    None,
  );
}

macro_rules! golden_qwen3_gguf {
  ($name:ident, $id:literal, $dtype:expr) => {
    mod $name {
      use super::*;

      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn matches_the_quantized_and_original_references() {
        check_checkpoint($id, $dtype);
      }
    }
  };
}

golden_qwen3_gguf!(qwen3_q8, "Qwen/Qwen3-Embedding-0.6B-GGUF", DType::F32);
golden_qwen3_gguf!(qwen3_q8_f16, "Qwen/Qwen3-Embedding-0.6B-GGUF", DType::F16);
golden_qwen3_gguf!(qwen3_q8_bf16, "Qwen/Qwen3-Embedding-0.6B-GGUF", DType::BF16);
