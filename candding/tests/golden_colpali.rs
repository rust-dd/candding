//! Compares ColPali's query and page token vectors and their MaxSim scores with ColPali Engine.

mod support;

use std::fs;

use candding::CanddingError;
use candding::DType;
use candding::Device;
use candding::MaskedRowFill;
use candding::MultiVectorEmbedding;
use candding::MultiVectorImageEmbedding;
use candding::ScoreReduction;
use candding::multi_vector::late_interaction_score;
use candding::registry;
use serde::Deserialize;

#[derive(Deserialize)]
struct Meta {
  model_id: String,
  checkpoint: String,
  revision: String,
  dtype: String,
  dim: usize,
  queries: Vec<String>,
  query_token_ids: Vec<Vec<u32>>,
  image_directory: String,
  images: Vec<String>,
  image_token_count: usize,
  page_suffix_ids: Vec<u32>,
  query_to_page_top1: Vec<usize>,
}

struct Reference {
  meta: Meta,
  queries: Vec<MultiVectorEmbedding>,
  pages: Vec<MultiVectorEmbedding>,
  scores: Vec<Vec<f32>>,
}

impl Reference {
  fn load() -> Self {
    let dir = support::fixture_dir("vidore/colpali-v1.3");
    let meta: Meta =
      serde_json::from_slice(&fs::read(dir.join("colpali_meta.json")).unwrap()).unwrap();
    let tensors =
      candle_core::safetensors::load(dir.join("colpali.safetensors"), &Device::Cpu).unwrap();
    let matrices = |prefix: &str, count: usize| {
      (0..count)
        .map(|i| {
          let rows = tensors[&format!("{prefix}_{i}")].to_vec2::<f32>().unwrap();
          MultiVectorEmbedding::from_rows(meta.dim, rows)
        })
        .collect()
    };
    Self {
      queries: matrices("query", meta.queries.len()),
      pages: matrices("page", meta.images.len()),
      scores: tensors["scores"].to_vec2::<f32>().unwrap(),
      meta,
    }
  }

  fn scores_match(
    &self,
    queries: &[MultiVectorEmbedding],
    pages: &[MultiVectorEmbedding],
    tolerance: f32,
  ) -> bool {
    assert_eq!(queries.len(), self.scores.len());
    let mut matched = true;
    for (i, (query, expected)) in queries.iter().zip(&self.scores).enumerate() {
      assert_eq!(pages.len(), expected.len());
      let scores: Vec<f32> = pages
        .iter()
        .map(|page| late_interaction_score(query, None, page, None, MaskedRowFill::Zero))
        .collect();
      let difference = support::max_abs_diff(&scores, expected);
      eprintln!("query {i} MaxSim {scores:?}, expected {expected:?}, max abs {difference:e}");
      let best = scores
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
      matched &= scores.iter().all(|s| s.is_finite())
        && difference <= tolerance
        && best == self.meta.query_to_page_top1[i];
    }
    matched
  }
}

#[test]
fn stored_token_rows_reproduce_the_query_page_matches() {
  let reference = Reference::load();
  let meta = &reference.meta;
  assert_eq!(meta.dim, 128);
  let descriptor = registry::multi_vector::lookup(&meta.model_id).unwrap();
  assert_eq!(descriptor.id, meta.checkpoint);
  assert_eq!(descriptor.score_reduction, ScoreReduction::Sum);
  assert_eq!(meta.query_to_page_top1, [0, 1]);
  assert_eq!(meta.image_token_count, 1024);
  assert_eq!(meta.page_suffix_ids, [2, 50721, 573, 2416, 235265, 108]);
  for (matrix, ids) in reference.queries.iter().zip(&meta.query_token_ids) {
    assert_eq!(matrix.row_count(), ids.len());
    assert!(ids.starts_with(&[2, 5098, 235292]));
    assert!(ids.ends_with(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 108]));
  }
  for matrix in &reference.pages {
    assert_eq!(
      matrix.row_count(),
      meta.image_token_count + meta.page_suffix_ids.len()
    );
  }
  for matrix in reference.pages.iter().chain(&reference.queries) {
    assert!(
      matrix
        .rows()
        .all(|row| (support::norm(row) - 1.).abs() < 1e-6)
    );
  }
  assert!(reference.scores_match(&reference.queries, &reference.pages, 1e-5));
}

fn embeddings_match(
  label: &str,
  actual: &[MultiVectorEmbedding],
  expected: &[MultiVectorEmbedding],
  tolerance: &support::Tolerance,
) -> bool {
  assert_eq!(actual.len(), expected.len(), "{label} input count");
  let mut failed = false;
  for (i, (matrix, reference)) in actual.iter().zip(expected).enumerate() {
    assert_eq!(matrix.dim(), reference.dim(), "{label} {i} width");
    assert_eq!(
      matrix.row_count(),
      reference.row_count(),
      "{label} {i} row count"
    );
    let mut min_cosine = 1.0_f32;
    let mut max_abs = 0.0_f32;
    let mut max_norm_error = 0.0_f32;
    for (row, expected_row) in matrix.rows().zip(reference.rows()) {
      let cosine = support::cosine(row, expected_row);
      let diff = support::max_abs_diff(
        &support::normalized(row),
        &support::normalized(expected_row),
      );
      let norm_error = (support::norm(row) - 1.).abs();
      failed |=
        !(cosine >= tolerance.cosine && diff <= tolerance.max_abs && norm_error <= tolerance.norm);
      min_cosine = min_cosine.min(cosine);
      max_abs = max_abs.max(diff);
      max_norm_error = max_norm_error.max(norm_error);
    }
    eprintln!(
      "{label} {i}: {} rows, min cosine {min_cosine:.8}, max abs {max_abs:.4e}, max norm error {max_norm_error:.4e}",
      matrix.row_count()
    );
  }
  !failed
}

fn check_checkpoint(id: &str, dtype: DType) {
  let reference = Reference::load();
  let meta = &reference.meta;
  assert_eq!(id, meta.checkpoint);
  let device = support::test_device();
  let builder = MultiVectorImageEmbedding::builder(id)
    .revision(&meta.revision)
    .dtype(dtype)
    .device(device.clone());
  if !support::multi_vector_dtype_runs_on(id, &device, dtype) {
    let err = builder
      .build()
      .err()
      .expect("unsupported ColPali dtype must fail to build");
    assert!(
      matches!(
        err,
        CanddingError::UnsupportedOnDevice { .. } | CanddingError::UnsupportedDtype { .. }
      ),
      "{err}"
    );
    return;
  }
  let model = builder.build().expect("ColPali checkpoint");
  assert_eq!(model.weights_dtype(), dtype);
  if device.is_cpu() || device.is_metal() {
    assert_eq!(model.compute_dtype(), DType::F32);
  }
  assert_eq!(model.dim(), meta.dim);
  let token_counts: Vec<_> = meta.query_token_ids.iter().map(Vec::len).collect();
  assert_eq!(
    model.query_token_count(&meta.queries).unwrap(),
    token_counts
  );
  let tolerance = support::tolerance_for_dtype(&device, dtype, &meta.dtype);
  let queries = model
    .query_embed(&meta.queries, Some(2))
    .expect("query batch");
  let singles = model
    .query_embed(&meta.queries, Some(1))
    .expect("individual queries");
  for (single, batched) in singles.iter().zip(&queries) {
    assert_eq!(single.row_count(), batched.row_count());
    for (a, b) in single.rows().zip(batched.rows()) {
      assert!(
        support::max_abs_diff(a, b) <= tolerance.single_vs_batch,
        "query single vs batch"
      );
    }
  }
  let dir = support::fixtures().join(&meta.image_directory);
  let paths: Vec<_> = meta.images.iter().map(|name| dir.join(name)).collect();
  let pages = model.embed(&paths, Some(2)).expect("page batch");
  let score_tol = support::multi_vector_tolerance_for_dtype(&device, dtype, &meta.dtype);
  let queries_match = embeddings_match("query", &queries, &reference.queries, &tolerance);
  let pages_match = embeddings_match("page", &pages, &reference.pages, &tolerance);
  let scores_match = reference.scores_match(&queries, &pages, score_tol.score_max_abs);
  assert!(
    queries_match && pages_match && scores_match,
    "queries {queries_match}, pages {pages_match}, MaxSim {scores_match}: cosine ≥ {}, max abs ≤ {}, norm error ≤ {}, score error ≤ {}",
    tolerance.cosine,
    tolerance.max_abs,
    tolerance.norm,
    score_tol.score_max_abs
  );
}

macro_rules! golden_colpali {
  ($module:ident, $id:literal, $dtype:expr) => {
    mod $module {
      use super::*;

      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn query_and_page_rows_and_scores_match_colpali_engine() {
        check_checkpoint($id, $dtype);
      }
    }
  };
}

golden_colpali!(colpali_v1_3, "vidore/colpali-v1.3-merged", DType::F32);
golden_colpali!(colpali_v1_3_f16, "vidore/colpali-v1.3-merged", DType::F16);
golden_colpali!(colpali_v1_3_bf16, "vidore/colpali-v1.3-merged", DType::BF16);
