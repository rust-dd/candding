//! Compares the base encoder and each task adapter with Jina's pinned CPU reference.

mod support;

use std::collections::HashMap;
use std::fs;

use candding::CanddingError;
use candding::DType;
use candding::Device;
use candding::TextEmbedding;
use candle_core::Tensor;
use serde::Deserialize;

#[derive(Deserialize)]
struct Metadata {
  revision: String,
  tasks: Vec<String>,
  texts: Vec<String>,
}

struct Reference {
  meta: Metadata,
  vectors: HashMap<String, Tensor>,
}

impl Reference {
  fn load(id: &str) -> Self {
    let dir = support::fixture_dir(id);
    Self {
      meta: serde_json::from_slice(&fs::read(dir.join("meta.json")).unwrap()).unwrap(),
      vectors: candle_core::safetensors::load(dir.join("adapters.safetensors"), &Device::Cpu)
        .unwrap(),
    }
  }

  fn check(&self, key: &str, actual: &[Vec<f32>], tol: &support::Tolerance) {
    let expected = self.vectors[key].to_vec2::<f32>().unwrap();
    assert_eq!(actual.len(), expected.len());
    for (index, (got, want)) in actual.iter().zip(&expected).enumerate() {
      support::assert_close(&format!("{key}[{index}]"), got, want, tol);
      let scale = support::norm(got) / support::norm(want);
      assert!(
        (scale - 1.).abs() <= tol.max_abs,
        "{key}[{index}]: norm ratio {scale}"
      );
    }
  }
}

fn check_checkpoint(id: &str, dtype: DType) {
  let reference = Reference::load(id);
  let device = support::test_device();
  let builder = || {
    TextEmbedding::builder(id)
      .revision(&reference.meta.revision)
      .dtype(dtype)
      .device(device.clone())
  };
  if !support::dtype_runs_on(id, &device, dtype) {
    assert!(matches!(
      builder().build().err(),
      Some(CanddingError::UnsupportedOnDevice { .. } | CanddingError::UnsupportedDtype { .. })
    ));
    return;
  }
  let model = builder().build().unwrap();
  assert_eq!(model.weights_dtype(), dtype);
  assert_eq!((model.dim(), model.max_length()), (1024, 8192));
  let texts = &reference.meta.texts;
  let tol = support::tolerance_for_dtype(&device, dtype, "float32");
  reference.check("base", &model.embed(texts, Some(2)).unwrap(), &tol);
  for task in &reference.meta.tasks {
    let actual = model.embed_with_task(texts, task, None, Some(2)).unwrap();
    reference.check(task, &actual, &tol);
  }
  reference.check(
    "retrieval.query",
    &model.query_embed(texts, None).unwrap(),
    &tol,
  );
  reference.check(
    "retrieval.passage",
    &model.passage_embed(texts, None).unwrap(),
    &tol,
  );
  reference.check(
    "truncated_32",
    &model.query_embed_dim(texts, 32, None).unwrap(),
    &tol,
  );
  assert!(matches!(
    model.embed_with_task(texts, "unknown", None, None),
    Err(CanddingError::UnsupportedTask { .. })
  ));
  assert!(matches!(
    model.embed_dim(texts, 33, None),
    Err(CanddingError::UnsupportedMatryoshkaDimension { .. })
  ));
  drop(model);
  let raw = builder().normalize(false).build().unwrap();
  reference.check(
    "unnormalized",
    &raw
      .embed_with_task(texts, "classification", None, None)
      .unwrap(),
    &tol,
  );
}

macro_rules! golden_jina_v3 {
  ($name:ident, $id:literal, $dtype:expr) => {
    mod $name {
      use super::*;

      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn tasks_match_the_checkpoint() {
        check_checkpoint($id, $dtype);
      }
    }
  };
}

golden_jina_v3!(jina_v3, "jinaai/jina-embeddings-v3", DType::F32);
golden_jina_v3!(jina_v3_f16, "jinaai/jina-embeddings-v3", DType::F16);
golden_jina_v3!(jina_v3_bf16, "jinaai/jina-embeddings-v3", DType::BF16);
