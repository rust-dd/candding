//! Multi-vector fixtures: offset-delimited rows per input plus the reference's late-interaction score matrix.

use std::collections::HashMap;
use std::fs;

use candding::Device;
use candding::MultiVectorEmbedding;
use candle_core::DType;
use candle_core::Tensor;
use serde::Deserialize;

use super::fixture_dir;

mod tolerance;

pub use tolerance::MultiVectorTolerance;
pub use tolerance::multi_vector_tolerance_for_dtype;

#[derive(Deserialize)]
pub struct MultiVectorMeta {
  pub model_id: String,
  pub head: String,
  pub dim: usize,
  pub max_length: usize,
  pub n_inputs: usize,
  /// `float32` or `bfloat16`: the dtype the reference ran the encoder in.
  #[serde(default = "float32")]
  pub dtype: String,
  pub keeps_cls_row: bool,
  pub projection_in: usize,
  pub projection_out: usize,
  pub projection_bias: bool,
  pub normalize: bool,
  pub score_reduction: String,
  #[serde(default)]
  pub empty_tokens: Option<usize>,
  #[serde(default)]
  pub long_tokens: Option<usize>,
  /// Rows the reference disagrees on in row count for a tokenization reason, never a numeric one.
  #[serde(default)]
  pub expected_row_count_divergence: Vec<ExpectedRowCountDivergence>,
}

fn float32() -> String {
  "float32".to_string()
}

/// The reference's `AutoTokenizer` and the published `tokenizer.json` give this row different ids, so the counts differ.
#[derive(Deserialize)]
pub struct ExpectedRowCountDivergence {
  pub row: usize,
  pub name: String,
  pub candding_rows: usize,
  pub reference_rows: usize,
}

/// `scores[i][j]` is input `i` as the query against input `j` as the document.
pub struct MultiVectorReference {
  pub raw: Vec<MultiVectorEmbedding>,
  pub query: Vec<MultiVectorEmbedding>,
  pub passage: Vec<MultiVectorEmbedding>,
  pub scores: Vec<Vec<f32>>,
  pub meta: MultiVectorMeta,
}

pub fn multi_vector_dtype_runs_on(model: &str, device: &Device, dtype: DType) -> bool {
  if device.is_cpu() && dtype == DType::BF16 {
    return false;
  }
  candding::registry::multi_vector::lookup(model)
    .map(|d| d.dtype_backends.status(dtype, device) != candding::registry::Support::Unsupported)
    .unwrap_or(true)
}

pub fn load_multi_vector_reference(model_id: &str) -> MultiVectorReference {
  let dir = fixture_dir(model_id);
  let tensors: HashMap<String, Tensor> =
    candle_core::safetensors::load(dir.join("multi_vector.safetensors"), &Device::Cpu)
      .expect("multi_vector.safetensors");
  let meta: MultiVectorMeta = serde_json::from_str(
    &fs::read_to_string(dir.join("multi_vector_meta.json")).expect("multi_vector_meta.json"),
  )
  .expect("multi_vector_meta.json parses");
  assert_head_matches_registry(model_id, &meta.head, &meta.score_reduction);
  let scores = tensors["scores"].to_vec2::<f32>().expect("scores");
  MultiVectorReference {
    raw: rows_from_offsets(&tensors, "raw", meta.dim),
    query: rows_from_offsets(&tensors, "query", meta.dim),
    passage: rows_from_offsets(&tensors, "passage", meta.dim),
    scores,
    meta,
  }
}

fn assert_head_matches_registry(model_id: &str, head: &str, score_reduction: &str) {
  let Some(descriptor) = candding::registry::multi_vector::lookup(model_id) else {
    return;
  };
  let registered_head =
    serde_json::to_value(descriptor.head).expect("MultiVectorHead always serializes to a string");
  assert_eq!(
    serde_json::Value::String(head.to_string()),
    registered_head,
    "{model_id}: multi_vector_meta.json's \"head\" ({head:?}) does not match the registry's own \
     MultiVectorHead ({registered_head}) for this id — regenerate the fixture or fix the registry entry"
  );
  let registered_reduction = serde_json::to_value(descriptor.score_reduction)
    .expect("ScoreReduction always serializes to a string");
  assert_eq!(
    serde_json::Value::String(score_reduction.to_string()),
    registered_reduction,
    "{model_id}: multi_vector_meta.json's \"score_reduction\" ({score_reduction:?}) does not match the \
     registry's own ScoreReduction ({registered_reduction}) for this id — a swapped reduction must fail here, \
     not silently score every fixture with the wrong formula"
  );
}

/// `values` is `(total_rows, dim)` row-major and `offsets` holds `n_inputs + 1` cumulative row counts.
fn rows_from_offsets(
  tensors: &HashMap<String, Tensor>,
  name: &str,
  dim: usize,
) -> Vec<MultiVectorEmbedding> {
  let values = tensors[format!("{name}_values").as_str()]
    .to_dtype(DType::F32)
    .expect("values dtype")
    .to_vec2::<f32>()
    .expect("values");
  let offsets = tensors[format!("{name}_offsets").as_str()]
    .to_vec1::<u32>()
    .expect("offsets");
  offsets
    .windows(2)
    .map(|pair| {
      let (start, end) = (pair[0] as usize, pair[1] as usize);
      MultiVectorEmbedding::from_rows(dim, values[start..end].iter().cloned())
    })
    .collect()
}

/// A row named in `expected_row_count_divergence` is checked against the recorded row counts and nothing else.
pub fn assert_multi_vector_row(
  label: &str,
  row: usize,
  actual: &MultiVectorEmbedding,
  expected: &MultiVectorEmbedding,
  tol: &MultiVectorTolerance,
  meta: &MultiVectorMeta,
) {
  if let Some(div) = meta
    .expected_row_count_divergence
    .iter()
    .find(|d| d.row == row)
  {
    assert!(
      actual.row_count() == div.candding_rows && expected.row_count() == div.reference_rows,
      "{label} ({}): the recorded divergence is stale — candding now returns {} rows (recorded {}), the \
       reference {} rows (recorded {}); if the two genuinely agree now, remove this row from \
       multi_vector_meta.json's expected_row_count_divergence and let it compare normally",
      div.name,
      actual.row_count(),
      div.candding_rows,
      expected.row_count(),
      div.reference_rows
    );
    return;
  }
  assert_eq!(
    actual.row_count(),
    expected.row_count(),
    "{label}: row count"
  );
  for (i, (a, e)) in actual.rows().zip(expected.rows()).enumerate() {
    let cos = super::cosine(a, e);
    let diff = super::max_abs_diff(&super::normalized(a), &super::normalized(e));
    assert!(
      cos >= tol.cosine && diff <= tol.max_abs,
      "{label}[{i}]: cosine {cos:.6} (min {}) max_abs {diff:.2e} (max {:.0e})\n actual   {a:?}\n expected {e:?}",
      tol.cosine,
      tol.max_abs
    );
  }
}

#[cfg(test)]
mod tests;
