//! One `n_inputs x n_inputs` score matrix per fixture: `scores[i][j]` is item `i` as the query against item `j`.

use std::collections::HashMap;
use std::fs;

use candding::Device;
use candle_core::DType;
use candle_core::Tensor;
use serde::Deserialize;

use super::fixture_dir;

mod ids;
mod tolerance;

pub use ids::pair_ids;
pub use tolerance::DeviceMaxAbs;
pub use tolerance::HALF_PRECISION_FACTOR;
pub use tolerance::HalfPrecisionMaxAbs;
pub use tolerance::RerankTolerance;
pub use tolerance::rerank_tolerance_for_dtype;

#[derive(Deserialize)]
pub struct RerankMeta {
  pub model_id: String,
  pub head: serde_json::Value,
  /// A raw logit and a sigmoid both look plausible, so a swapped activation must fail the registry check.
  pub score_activation: String,
  pub input: serde_json::Value,
  pub max_length: usize,
  pub n_inputs: usize,
  #[serde(default = "float32")]
  pub dtype: String,
  /// The `empty`/`empty` pair's token count under the checkpoint's own policy.
  pub empty_tokens: usize,
  pub long_tokens: usize,
  /// `pair_tokens[i][j]` is item `i` as the query against item `j`, summed over a windowed input's windows.
  pub pair_tokens: Vec<Vec<usize>>,
  /// `window_tokens[i][j]` holds each window of item `j` cut for item `i` as the query; `None` unless windowed.
  #[serde(default)]
  pub window_tokens: Option<Vec<Vec<Vec<usize>>>>,
  #[serde(default)]
  pub windowed_pair: Option<WindowedPair>,
  pub sample_pair: SamplePair,
  #[serde(default)]
  pub prompt: Option<PromptMeta>,
  /// Pairs the reference's own untruncated tokenization found longer than `max_length`.
  #[serde(default)]
  pub truncated_pairs: Vec<[usize; 2]>,
  /// The reference's own worst deviation from its float32 matrix per half dtype and device.
  pub half_precision_max_abs: HalfPrecisionMaxAbs,
  /// The descriptor's `reference_route` without its `check`; `{"kind": "plain"}` for the plain load.
  pub reference_route: serde_json::Value,
}

fn float32() -> String {
  "float32".to_string()
}

#[derive(Deserialize)]
pub struct SamplePair {
  pub query: usize,
  pub document: usize,
  pub ids: Vec<u32>,
}

#[derive(Deserialize)]
pub struct WindowedPair {
  pub query: usize,
  pub document: usize,
  pub windows: Vec<Vec<u32>>,
}

#[derive(Deserialize)]
pub struct PromptMeta {
  pub prefix_tokens: usize,
  pub suffix_tokens: usize,
}

pub struct RerankReference {
  pub scores: Vec<Vec<f32>>,
  pub meta: RerankMeta,
}

pub fn rerank_dtype_runs_on(model: &str, device: &Device, dtype: DType) -> bool {
  if device.is_cpu() && dtype == DType::BF16 {
    return false;
  }
  candding::registry::rerank::lookup(model)
    .map(|d| d.dtype_backends.status(dtype, device) != candding::registry::Support::Unsupported)
    .unwrap_or(true)
}

pub fn load_rerank_reference(model_id: &str) -> RerankReference {
  let dir = fixture_dir(model_id);
  let tensors: HashMap<String, Tensor> =
    candle_core::safetensors::load(dir.join("rerank.safetensors"), &Device::Cpu)
      .expect("rerank.safetensors");
  let meta_path = dir.join("rerank_meta.json");
  let meta = parse_rerank_meta(
    &meta_path.display().to_string(),
    &fs::read_to_string(&meta_path).expect("rerank_meta.json"),
  );
  assert_registry_matches(&meta);
  let scores = tensors["scores"].to_vec2::<f32>().expect("scores");
  RerankReference { scores, meta }
}

pub fn parse_rerank_meta(fixture: &str, text: &str) -> RerankMeta {
  let meta: RerankMeta = serde_json::from_str(text).unwrap_or_else(|err| {
    panic!("{fixture}: {err}; regenerate it with `just golden-rerank <model id>`, which reads the model's descriptor from scripts/rerank/")
  });
  assert_eq!(
    meta.dtype, "float32",
    "{fixture}: a rerank reference must be float32, the matrix its half_precision_max_abs is measured against"
  );
  meta
}

fn assert_registry_matches(meta: &RerankMeta) {
  let Some(descriptor) = candding::registry::rerank::lookup(&meta.model_id) else {
    return;
  };
  let check = |field: &str, fixture: &serde_json::Value, registered: serde_json::Value| {
    assert_eq!(
      fixture, &registered,
      "{}: rerank_meta.json's {field:?} ({fixture}) does not match the registry's own value \
       ({registered}) for this id — regenerate the fixture or fix the registry entry",
      meta.model_id
    );
  };
  check("head", &meta.head, fixture_head(descriptor.head));
  check(
    "score_activation",
    &serde_json::Value::String(meta.score_activation.clone()),
    serde_json::to_value(descriptor.score_activation)
      .expect("ScoreActivation always serializes to a string"),
  );
  check(
    "input",
    &meta.input,
    serde_json::to_value(&descriptor.input).expect("RerankInput always serializes"),
  );
}

/// The registry's head as a fixture records it: all of it but a logit-score head's `unembedding`.
pub fn fixture_head(head: candding::RerankHead) -> serde_json::Value {
  let mut value = serde_json::to_value(head).expect("RerankHead always serializes");
  if let Some(fields) = value.as_object_mut() {
    fields.remove("unembedding");
  }
  value
}

/// Returns the difference so `check_rerank_scores!` can report the worst pair a passing run measured.
pub fn assert_score(label: &str, actual: f32, expected: f32, tol: &RerankTolerance) -> f32 {
  let diff = (actual - expected).abs();
  assert!(
    diff <= tol.max_abs,
    "{label}: actual {actual} expected {expected} diff {diff:e} (max {:e})",
    tol.max_abs
  );
  diff
}

/// `assert_score`'s ceiling alone keeps the order only for scores more than twice the ceiling apart.
pub fn assert_ranking(label: &str, row: &[f32], reference: &[f32]) {
  assert_eq!(row.len(), reference.len(), "{label}: document count");
  for a in 0..reference.len() {
    for b in a + 1..reference.len() {
      let (expected_a, expected_b) = (reference[a], reference[b]);
      if expected_a == expected_b {
        continue;
      }
      let (actual_a, actual_b) = (row[a], row[b]);
      let same_order = if expected_a > expected_b {
        actual_a > actual_b
      } else {
        actual_a < actual_b
      };
      assert!(
        same_order,
        "{label}: documents {a} and {b} score {actual_a} and {actual_b}, the reference {expected_a} and {expected_b}"
      );
    }
  }
}

#[cfg(test)]
mod tests;
