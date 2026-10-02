//! Helpers shared by the golden and parity tests.

// `unused_imports`: every integration-test binary compiles this whole module fresh but invokes only a subset of
// its macros (`macros.rs`, `dtype_macros.rs`, `sparse_macros.rs` and `sparse_dtype_macros.rs` each carry `#![allow(unused_macros)]` for the
// same reason), and a re-export a given binary's macros never expand into is otherwise flagged as unused in
// that one compilation.
#![allow(dead_code, unused_imports)]
#[macro_use]
pub mod macros;
#[macro_use]
pub mod dtype_macros;
#[macro_use]
pub mod sparse_macros;
#[macro_use]
pub mod sparse_dtype_macros;
#[macro_use]
pub mod multi_vector_macros;
#[macro_use]
pub mod multi_vector_dtype_macros;
#[macro_use]
pub mod rerank_macros;
#[macro_use]
pub mod rerank_dtype_macros;

use std::fs;
use std::path::PathBuf;

use candding::Device;
use candding::device;
use serde::Deserialize;

#[derive(Deserialize)]
pub struct Inputs {
  pub items: Vec<Item>,
}

#[derive(Deserialize)]
pub struct Item {
  pub name: String,
  pub text: String,
}

#[derive(Deserialize)]
pub struct StsPair {
  pub a: String,
  pub b: String,
  pub score: f64,
}

pub fn fixtures() -> PathBuf {
  PathBuf::from(env!("CARGO_MANIFEST_DIR"))
    .join("tests")
    .join("fixtures")
}

pub fn fixture_dir(model_id: &str) -> PathBuf {
  fixtures().join(model_id.replace('/', "__"))
}

pub fn load_inputs() -> Vec<Item> {
  let text = fs::read_to_string(fixtures().join("inputs.json")).expect("inputs.json");
  serde_json::from_str::<Inputs>(&text)
    .expect("inputs.json parses")
    .items
}

pub fn load_sts() -> Vec<StsPair> {
  let text = fs::read_to_string(fixtures().join("stsb_mini.json")).expect("stsb_mini.json");
  serde_json::from_str(&text).expect("stsb_mini.json parses")
}

#[derive(Debug, PartialEq, Eq)]
pub enum TestDevice {
  Cpu,
  Auto,
}

/// `CANDDING_TEST_DEVICE`: unset or `cpu` is the CPU and `auto` the compiled accelerator; anything else is refused, so
/// a typo cannot quietly turn an accelerator run into a CPU one.
pub fn parse_test_device(value: Option<&str>) -> Result<TestDevice, String> {
  match value {
    None | Some("cpu") => Ok(TestDevice::Cpu),
    Some("auto") => Ok(TestDevice::Auto),
    Some(other) => Err(format!(
      "CANDDING_TEST_DEVICE={other:?} is not `auto` or `cpu`"
    )),
  }
}

pub fn test_device() -> Device {
  let value = std::env::var_os("CANDDING_TEST_DEVICE");
  match parse_test_device(value.as_ref().map(|v| v.to_string_lossy()).as_deref()) {
    Ok(TestDevice::Auto) => device::auto().expect("accelerator"),
    Ok(TestDevice::Cpu) => device::cpu(),
    Err(message) => panic!("{message}"),
  }
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
  a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub fn norm(a: &[f32]) -> f32 {
  dot(a, a).sqrt()
}

pub fn normalized(a: &[f32]) -> Vec<f32> {
  let n = norm(a).max(1e-12);
  a.iter().map(|x| x / n).collect()
}

pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
  dot(a, b) / (norm(a) * norm(b)).max(1e-12)
}

pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
  a.iter()
    .zip(b)
    .map(|(x, y)| (x - y).abs())
    .fold(0.0, f32::max)
}

/// Compares one vector with its reference using cosine and the max-abs distance of the normalized vectors.
pub fn assert_close(label: &str, actual: &[f32], expected: &[f32], tol: &Tolerance) {
  assert_eq!(actual.len(), expected.len(), "{label}: dimension");
  let cos = cosine(actual, expected);
  let diff = max_abs_diff(&normalized(actual), &normalized(expected));
  let head = actual.len().min(6);
  assert!(
    cos >= tol.cosine && diff <= tol.max_abs,
    "{label}: cosine {cos:.6} (min {}) max_abs {diff:.2e} (max {:.0e})\n actual   {:?}\n expected {:?}",
    tol.cosine,
    tol.max_abs,
    &actual[..head],
    &expected[..head]
  );
}

/// Passes when the stored snapshot is within 1e-3 of `values`; otherwise defers to insta so the diff is readable.
pub fn assert_snapshot_close(name: &str, values: &[f32]) {
  let file = format!("{}__{}.snap", module_path!().replace("::", "__"), name);
  let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
    .join("tests")
    .join("snapshots")
    .join(file);
  if let Ok(text) = fs::read_to_string(&path) {
    let stored: Vec<f32> = text
      .lines()
      .filter_map(|line| line.trim().strip_prefix("- "))
      .filter_map(|value| value.parse().ok())
      .collect();
    if stored.len() == values.len() && max_abs_diff(&stored, values) <= 1e-3 {
      return;
    }
  }
  let rounded: Vec<f32> = values
    .iter()
    .map(|v| (v * 1000.0).round() / 1000.0)
    .collect();
  // insta resolves `snapshot_path` against this file's own directory, not the test target's.
  insta::with_settings!({snapshot_path => "../snapshots"}, {
    insta::assert_yaml_snapshot!(name.to_string(), rounded);
  });
}

mod dense;
mod multi_vector;
mod rerank;
mod sparse;
mod stats;
mod tests;

pub use dense::Meta;
pub use dense::Reference;
pub use dense::Tolerance;
pub use dense::dtype_runs_on;
pub use dense::load_reference;
pub use dense::tolerance_for;
pub use dense::tolerance_for_dtype;
pub use multi_vector::ExpectedRowCountDivergence;
pub use multi_vector::MultiVectorMeta;
pub use multi_vector::MultiVectorReference;
pub use multi_vector::MultiVectorTolerance;
pub use multi_vector::assert_multi_vector_row;
pub use multi_vector::load_multi_vector_reference;
pub use multi_vector::multi_vector_dtype_runs_on;
pub use multi_vector::multi_vector_tolerance_for_dtype;
pub use rerank::RerankMeta;
pub use rerank::RerankReference;
pub use rerank::RerankTolerance;
pub use rerank::assert_ranking;
pub use rerank::assert_score;
pub use rerank::load_rerank_reference;
pub use rerank::pair_ids;
pub use rerank::rerank_dtype_runs_on;
pub use rerank::rerank_tolerance_for_dtype;
pub use sparse::ExpectedDivergence;
pub use sparse::SparseMeta;
pub use sparse::SparseReference;
pub use sparse::SparseTolerance;
pub use sparse::assert_sparse_close;
pub use sparse::assert_sparse_row;
pub use sparse::load_sparse_reference;
pub use sparse::sparse_dtype_runs_on;
pub use sparse::sparse_tolerance_for_dtype;
pub use stats::spearman;
