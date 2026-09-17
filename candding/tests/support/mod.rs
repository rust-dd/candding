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

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

use candding::Device;
use candding::device;
use candle_core::DType;
use candle_core::Tensor;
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
pub struct Meta {
  pub model_id: String,
  pub dim: usize,
  pub normalize: bool,
  /// Whether the reference applied the LayerNorm after pooling; `None` for a fixture written before the generator
  /// recorded it.
  #[serde(default)]
  pub layer_norm_after_pooling: Option<bool>,
  pub max_length: usize,
  pub n_inputs: usize,
  pub sts_spearman: f64,
  /// `float32` or `bfloat16`: the dtype the reference model ran in.
  #[serde(default = "float32")]
  pub dtype: String,
  /// Token counts of the empty and the `long` fixture through the reference tokenizer, written by newer generators.
  #[serde(default)]
  pub empty_tokens: Option<usize>,
  #[serde(default)]
  pub long_tokens: Option<usize>,
  /// Whether sentence-transformers' rebuilt tokenizer differed from the published `tokenizer.json` at each stage,
  /// which is what decides whether these vectors depended on the generator pinning it back. `None` for a fixture
  /// written before the generator recorded the measurement, whose `tokenizer_pinned` said only that a pin ran.
  #[serde(default)]
  pub tokenizer_normalizer_differed: Option<bool>,
  #[serde(default)]
  pub tokenizer_pre_tokenizer_differed: Option<bool>,
}

fn float32() -> String {
  "float32".to_string()
}

#[derive(Deserialize)]
pub struct StsPair {
  pub a: String,
  pub b: String,
  pub score: f64,
}

pub struct Reference {
  pub raw: Vec<Vec<f32>>,
  pub query: Vec<Vec<f32>>,
  pub passage: Vec<Vec<f32>>,
  pub meta: Meta,
}

pub struct Tolerance {
  pub cosine: f32,
  pub max_abs: f32,
  pub single_vs_batch: f32,
  pub norm: f32,
  pub sts_slack: f64,
}

impl Tolerance {
  /// F32 model against the fp32 reference on CPU.
  pub const F32_CPU: Tolerance = Tolerance {
    cosine: 0.9999,
    max_abs: 1e-4,
    single_vs_batch: 1e-5,
    norm: 1e-5,
    sts_slack: 0.02,
  };
  /// F32 model against the fp32 reference on Metal or CUDA.
  pub const F32_ACCEL: Tolerance = Tolerance {
    cosine: 0.999,
    max_abs: 1e-2,
    single_vs_batch: 1e-3,
    norm: 1e-3,
    sts_slack: 0.05,
  };
  /// F16 or BF16 model against an fp32 or bf16 reference, on any device. The max-abs ceiling is calibrated against the reference implementation: sentence-transformers' own bf16 run of Qwen3-Embedding-0.6B sits 1.81e-2 from its fp32 run (cosine 0.999703) on the one-token empty-string fixture, so the ceiling is 5e-2 and the cosine floor stays 0.998. candding's own worst cases on that fixture were BF16 on Metal at cosine 0.999264 and max-abs 3.01e-2, and F16 on CPU at cosine 0.997143 and max-abs 2.55e-2 (candle's CPU f16 matmul accumulates in f16), which is why the F16 modules run on the accelerator only.
  pub const HALF: Tolerance = Tolerance {
    cosine: 0.998,
    max_abs: 5e-2,
    single_vs_batch: 5e-3,
    norm: 1e-3,
    sts_slack: 0.05,
  };
  /// A BF16 model, which keeps eight mantissa bits against F16's eleven. The reference implementation cannot hold
  /// the HALF floor there either: on Metal, sentence-transformers' own bf16 run of BAAI/bge-large-en-v1.5 sits at
  /// cosine 0.996767 from its fp32 vectors for the empty-string fixture, and mixedbread-ai/mxbai-embed-large-v1 at
  /// 0.997061 for the whitespace one. The floor is 0.995, under what the format costs upstream; the max-abs ceiling
  /// stays 5e-2. Twelve of the thirteen BERT models clear 0.998 once the layer norms keep their statistics in F32;
  /// the exception is mxbai-embed-large-v1 on the empty string, two tokens through twenty-four layers, where
  /// candding measures 0.9955 against upstream's own 0.9971 worst case.
  pub const BF16: Tolerance = Tolerance {
    cosine: 0.995,
    max_abs: 5e-2,
    single_vs_batch: 5e-3,
    norm: 1e-3,
    sts_slack: 0.05,
  };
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

pub fn load_reference(model_id: &str) -> Reference {
  let dir = fixture_dir(model_id);
  let tensors: HashMap<String, Tensor> =
    candle_core::safetensors::load(dir.join("reference.safetensors"), &Device::Cpu)
      .expect("reference.safetensors");
  let rows = |name: &str| tensors[name].to_vec2::<f32>().expect(name);
  let meta: Meta =
    serde_json::from_str(&fs::read_to_string(dir.join("meta.json")).expect("meta.json"))
      .expect("meta.json parses");
  Reference {
    raw: rows("raw"),
    query: rows("query"),
    passage: rows("passage"),
    meta,
  }
}

/// `CANDDING_TEST_DEVICE=auto` runs the golden suite on the compiled accelerator.
pub fn test_device() -> Device {
  match std::env::var("CANDDING_TEST_DEVICE").as_deref() {
    Ok("auto") => device::auto().expect("accelerator"),
    _ => device::cpu(),
  }
}

pub fn tolerance_for(device: &Device) -> Tolerance {
  tolerance_for_dtype(device, DType::F32, "float32")
}

/// A BF16 model gets its own column, because eight mantissa bits cost more than eleven; every other half-precision
/// run, including an F32 model measured against a bf16 reference, gets HALF; F32 against fp32 gets the CPU or the
/// accelerator column.
pub fn tolerance_for_dtype(
  device: &Device,
  model_dtype: DType,
  reference_dtype: &str,
) -> Tolerance {
  if model_dtype == DType::BF16 {
    Tolerance::BF16
  } else if model_dtype != DType::F32 || reference_dtype != "float32" {
    Tolerance::HALF
  } else if device.is_cpu() {
    Tolerance::F32_CPU
  } else {
    Tolerance::F32_ACCEL
  }
}

/// candle has no CPU BF16 matmul, a catalog entry can mark a dtype unsupported for a model whose numbers do not
/// survive it, and an entry can mark one accelerator-only for a model that computes it correctly on a device and
/// not on the CPU; the dtype suites assert the builder's refusal in all three cases instead of skipping.
pub fn dtype_runs_on(model: &str, device: &Device, dtype: DType) -> bool {
  if device.is_cpu() && dtype == DType::BF16 {
    return false;
  }
  if device.is_cpu() && candding::registry::dtype_needs_accelerator(model, dtype) {
    return false;
  }
  candding::registry::lookup(model)
    .map(|d| d.dtypes.status(dtype) != candding::registry::Support::Unsupported)
    .unwrap_or(true)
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

mod sparse;
mod stats;
mod tests;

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
