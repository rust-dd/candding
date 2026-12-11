//! Compares OpenAI and Jina CLIP projections and similarities with each checkpoint's reference model.

mod support;

use std::fs;
use std::path::PathBuf;

use candding::CanddingError;
use candding::DType;
use candding::Device;
use candding::ImageEmbedding;
use candding::TextEmbedding;
use serde::Deserialize;
use support::Tolerance;

#[derive(Deserialize)]
struct Meta {
  model_id: String,
  revision: String,
  dtype: String,
  dim: usize,
  max_length: usize,
  texts: Vec<String>,
  token_lengths: Vec<usize>,
  images: Vec<String>,
  image_directory: Option<String>,
  text_to_image_top1: Vec<usize>,
  image_to_text_top1: Vec<usize>,
}

struct Reference {
  meta: Meta,
  text: Vec<Vec<f32>>,
  image: Vec<Vec<f32>>,
  similarity: Vec<Vec<f32>>,
  raw: Option<RawProjections>,
}

struct RawProjections {
  text: Vec<Vec<f32>>,
  image: Vec<Vec<f32>>,
}

impl Reference {
  fn load(id: &str) -> Self {
    let dir = support::fixture_dir(id);
    let meta: Meta =
      serde_json::from_slice(&fs::read(dir.join("clip_meta.json")).unwrap()).unwrap();
    assert_eq!(meta.model_id, id);
    let tensors =
      candle_core::safetensors::load(dir.join("clip.safetensors"), &Device::Cpu).unwrap();
    let rows = |key: &str| tensors[key].to_vec2::<f32>().unwrap();
    Self {
      meta,
      text: rows("text"),
      image: rows("image"),
      similarity: rows("similarity"),
      raw: tensors.contains_key("text_raw").then(|| RawProjections {
        text: rows("text_raw"),
        image: rows("image_raw"),
      }),
    }
  }
}

fn check_rows(
  label: &str,
  batched: &[Vec<f32>],
  expected: &[Vec<f32>],
  tolerance: &Tolerance,
  single: impl Fn(usize) -> candding::Result<Vec<Vec<f32>>>,
) {
  assert_eq!(batched.len(), expected.len(), "{label} row count");
  let mut min_cosine = 1.0_f32;
  let mut max_abs = 0.0_f32;
  let mut max_batch_diff = 0.0_f32;
  for (i, (actual, reference)) in batched.iter().zip(expected).enumerate() {
    let row = format!("{label} row {i}");
    support::assert_close(&row, actual, reference, tolerance);
    assert!(
      (support::norm(actual) - 1.).abs() <= tolerance.norm,
      "{row} norm"
    );
    let single = single(i).expect("single embedding");
    assert_eq!(single.len(), 1, "{row} single count");
    support::assert_close(&format!("{row} single"), &single[0], reference, tolerance);
    let batch_diff = support::max_abs_diff(actual, &single[0]);
    assert!(
      batch_diff <= tolerance.single_vs_batch,
      "{row} single vs batch {batch_diff:e}"
    );
    min_cosine = min_cosine.min(support::cosine(actual, reference));
    max_abs = max_abs.max(support::max_abs_diff(actual, reference));
    max_batch_diff = max_batch_diff.max(batch_diff);
  }
  eprintln!(
    "{label} min cosine {min_cosine:.8}, max abs {max_abs:.2e}, single vs batch {max_batch_diff:.2e}"
  );
}

fn top1(scores: impl Iterator<Item = f32>) -> usize {
  scores
    .enumerate()
    .max_by(|(_, a), (_, b)| a.total_cmp(b))
    .unwrap()
    .0
}

fn check_retrieval(texts: &[Vec<f32>], images: &[Vec<f32>], reference: &Reference, tolerance: f32) {
  // The first caption for each drawing is the retrieval set.
  let scores: Vec<Vec<f32>> = texts[..images.len()]
    .iter()
    .map(|text| {
      images
        .iter()
        .map(|image| support::dot(text, image))
        .collect()
    })
    .collect();
  assert_eq!(scores.len(), reference.similarity.len());
  for (i, (row, expected)) in scores.iter().zip(&reference.similarity).enumerate() {
    assert_eq!(row.len(), expected.len());
    let diff = support::max_abs_diff(row, expected);
    assert!(
      diff <= tolerance,
      "text {i} similarity max abs {diff:e}: {row:?} vs {expected:?}"
    );
  }
  let by_text: Vec<_> = scores.iter().map(|row| top1(row.iter().copied())).collect();
  let by_image: Vec<_> = (0..images.len())
    .map(|i| top1(scores.iter().map(|row| row[i])))
    .collect();
  assert_eq!(by_text, reference.meta.text_to_image_top1);
  assert_eq!(by_image, reference.meta.image_to_text_top1);
}

#[test]
fn stored_vectors_reproduce_the_caption_image_matches() {
  for (id, dim, limit) in [
    ("openai/clip-vit-base-patch32", 512, 77),
    ("jinaai/jina-clip-v1", 768, 512),
  ] {
    let reference = Reference::load(id);
    assert_eq!(reference.meta.dim, dim);
    assert_eq!(reference.meta.max_length, limit);
    assert_eq!(reference.meta.images.len(), 2);
    assert_eq!(reference.meta.texts.len(), reference.text.len());
    assert_eq!(reference.meta.images.len(), reference.image.len());
    assert_eq!(reference.meta.text_to_image_top1, [0, 1]);
    assert_eq!(reference.meta.image_to_text_top1, [0, 1]);
    for row in reference.text.iter().chain(&reference.image) {
      assert_eq!(row.len(), reference.meta.dim);
      assert!((support::norm(row) - 1.).abs() < 1e-6);
    }
    check_retrieval(&reference.text, &reference.image, &reference, 1e-6);
  }
}

fn check_raw(actual: &[Vec<f32>], expected: &[Vec<f32>], tolerance: &Tolerance) {
  assert_eq!(actual.len(), expected.len());
  for (row, reference) in actual.iter().zip(expected) {
    support::assert_close("unnormalized projection", row, reference, tolerance);
    let scale = support::norm(row) / support::norm(reference);
    assert!(
      (scale - 1.).abs() <= tolerance.max_abs,
      "raw projection norm ratio {scale}"
    );
  }
}

fn check_checkpoint(id: &str, dtype: DType) {
  let reference = Reference::load(id);
  let meta = &reference.meta;
  let device = support::test_device();
  let text = TextEmbedding::builder(id)
    .revision(&meta.revision)
    .dtype(dtype)
    .device(device.clone());
  let image = ImageEmbedding::builder(id)
    .revision(&meta.revision)
    .dtype(dtype)
    .device(device.clone());
  if !support::dtype_runs_on(id, &device, dtype) {
    for err in [text.build().err(), image.build().err()] {
      let err = err.expect("unsupported dtype must fail during build");
      assert!(
        matches!(
          err,
          CanddingError::UnsupportedOnDevice { .. } | CanddingError::UnsupportedDtype { .. }
        ),
        "{err}"
      );
    }
    return;
  }
  let tolerance = support::tolerance_for_dtype(&device, dtype, &meta.dtype);
  let text = text.build().expect("CLIP text tower");
  assert_eq!(text.weights_dtype(), dtype);
  assert_eq!(text.dim(), meta.dim);
  assert_eq!(text.max_length(), meta.max_length);
  assert_eq!(text.token_count(&meta.texts).unwrap(), meta.token_lengths);
  let texts = text.embed(&meta.texts, None).expect("text batch");
  check_rows(
    &format!("text {dtype:?}"),
    &texts,
    &reference.text,
    &tolerance,
    |i| text.embed(std::slice::from_ref(&meta.texts[i]), None),
  );
  drop(text);

  let image = image.build().expect("CLIP vision tower");
  assert_eq!(image.weights_dtype(), dtype);
  assert_eq!(image.dim(), meta.dim);
  let dir = meta
    .image_directory
    .as_ref()
    .map_or_else(|| support::fixture_dir(id), |d| support::fixtures().join(d));
  let paths: Vec<PathBuf> = meta.images.iter().map(|name| dir.join(name)).collect();
  let images = image.embed(&paths, None).expect("image path batch");
  check_rows(
    &format!("image {dtype:?}"),
    &images,
    &reference.image,
    &tolerance,
    |i| {
      let decoded = ::image::open(&paths[i]).unwrap();
      image.embed(&[decoded], None)
    },
  );
  check_retrieval(&texts, &images, &reference, tolerance.max_abs);
  drop(image);
  if let Some(raw) = &reference.raw {
    let text = TextEmbedding::builder(id)
      .revision(&meta.revision)
      .dtype(dtype)
      .device(device.clone())
      .normalize(false)
      .build()
      .unwrap();
    check_raw(
      &text.embed(&meta.texts, None).unwrap(),
      &raw.text,
      &tolerance,
    );
    drop(text);
    let image = ImageEmbedding::builder(id)
      .revision(&meta.revision)
      .dtype(dtype)
      .device(device)
      .normalize(false)
      .build()
      .unwrap();
    check_raw(&image.embed(&paths, None).unwrap(), &raw.image, &tolerance);
  }
}

macro_rules! golden_clip {
  ($module:ident, $id:literal, $dtype:expr) => {
    mod $module {
      use super::*;

      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn both_towers_and_retrieval_match_transformers() {
        check_checkpoint($id, $dtype);
      }
    }
  };
}

golden_clip!(
  clip_vit_base_patch32,
  "openai/clip-vit-base-patch32",
  DType::F32
);
golden_clip!(
  clip_vit_base_patch32_f16,
  "openai/clip-vit-base-patch32",
  DType::F16
);
golden_clip!(
  clip_vit_base_patch32_bf16,
  "openai/clip-vit-base-patch32",
  DType::BF16
);
golden_clip!(jina_clip_v1, "jinaai/jina-clip-v1", DType::F32);
golden_clip!(jina_clip_v1_f16, "jinaai/jina-clip-v1", DType::F16);
golden_clip!(jina_clip_v1_bf16, "jinaai/jina-clip-v1", DType::BF16);
