//! The rerank counterpart of this module's dense `Reference`/`Tolerance`, sparse `SparseReference`/
//! `SparseTolerance` and multi-vector `MultiVectorReference`/`MultiVectorTolerance`: one `n_inputs x n_inputs`
//! score matrix (`rerank.safetensors`'s own `scores` tensor, `scores[i][j]` being fixture item `i` as the query
//! against item `j` as the document) rather than a pooled vector, a sparse row or a per-token matrix — a
//! reranker's whole output is one number per pair, so there is nothing here shaped like
//! `multi_vector::rows_from_offsets`.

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
  /// `registry::rerank::RerankHead` in its serialized shape, `{"kind": "bert_pooler"}`, or for the logit-score head
  /// its kind and the two token ids the generator read from the checkpoint's `1_LogitScore/config.json`; checked
  /// against the registry entry's own serialization as a whole value by `load_rerank_reference` below, the drift
  /// guard `multi_vector::MultiVectorMeta::head`'s own doc names for its own catalog, all but the entry's
  /// `unembedding` (`fixture_head`).
  pub head: serde_json::Value,
  /// `crate::rerank::ScoreActivation`'s own serde spelling (`"identity"` or `"sigmoid"`), checked against the
  /// registry entry the same way `head` is — **the trap this milestone's own brief names by name**: a raw logit
  /// and a sigmoid-activated probability are both plausible numbers in the same range, so a swapped activation
  /// must fail here, not silently compare every fixture score against the wrong formula's output.
  pub score_activation: String,
  /// `registry::rerank::RerankInput` in its one serialized shape, `{"kind": "pair", "truncation": ...}`, checked
  /// against the registry entry's own serialization as a whole value, so a changed kind or a changed truncation
  /// policy fails the same way.
  pub input: serde_json::Value,
  pub max_length: usize,
  pub n_inputs: usize,
  /// The dtype the reference ran the encoder in: always `float32`, the matrix `half_precision_max_abs` is
  /// measured against, so `parse_rerank_meta` refuses any other value.
  #[serde(default = "float32")]
  pub dtype: String,
  /// The `empty`/`empty` pair's token count under the checkpoint's own policy, as the generator measured it.
  /// Required, like `long_tokens`; `counts::every_committed_rerank_fixture_counts_every_pair` checks both against
  /// `pair_tokens`.
  pub empty_tokens: usize,
  /// The `long`/`long` pair's token count, measured the same way.
  pub long_tokens: usize,
  /// Every pair's token count as its score was computed, `pair_tokens[i][j]` for item `i` as the query against item
  /// `j` as the document, summed over its windows for a windowed input. Required: the golden token-count test
  /// compares all of them.
  pub pair_tokens: Vec<Vec<usize>>,
  /// A windowed input's window lengths, `window_tokens[i][j]` holding each window of item `j` cut for item `i` as the
  /// query, in document order: how many windows the reference fed its model and how long each was, whose sum is
  /// `pair_tokens[i][j]`. Absent for a pair or a prompt input, which the model reads as one row per pair.
  #[serde(default)]
  pub window_tokens: Option<Vec<Vec<Vec<usize>>>>,
  /// A windowed input's one pair whose windows the generator records id for id: the `long` item against itself, its
  /// query capped and its document cut into several windows.
  #[serde(default)]
  pub windowed_pair: Option<WindowedPair>,
  /// The full ids the reference fed its model for one pair of two different texts, so a comparison sees which
  /// slot each text went to.
  pub sample_pair: SamplePair,
  /// A prompt entry's template measured through the published tokenizer by the generator: the lengths of the model
  /// card's own prefix and suffix. Absent for a pair entry.
  #[serde(default)]
  pub prompt: Option<PromptMeta>,
  /// Every `[i, j]` pair the generator's own second, untruncated tokenizer call found longer than `max_length` —
  /// not a claim about candding's own truncation (the generator has no way to compute that), only about the
  /// reference's own input.
  #[serde(default)]
  pub truncated_pairs: Vec<[usize; 2]>,
  /// The reference's own worst deviation from its float32 matrix at each half dtype and device, written by the
  /// generator; every F16 and BF16 ceiling derives from it (`tolerance.rs`). Required, with no default: a fixture
  /// without it fails to load and names itself.
  pub half_precision_max_abs: HalfPrecisionMaxAbs,
  /// The route the reference loaded the model through, the descriptor's `reference_route` without the `check` that
  /// proved it, `{"kind": "plain"}` for the plain load. Required, like `half_precision_max_abs`: a fixture written
  /// before the generator recorded routes fails to load and names itself.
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

/// Mirrors `multi_vector::multi_vector_dtype_runs_on`/`sparse::sparse_dtype_runs_on` against the rerank registry,
/// reading the per-device row `TextCrossEncoderBuilder::build` refuses from.
pub fn rerank_dtype_runs_on(model: &str, device: &Device, dtype: DType) -> bool {
  if device.is_cpu() && dtype == DType::BF16 {
    return false;
  }
  candding::registry::rerank::lookup(model)
    .map(|d| d.dtype_backends.status(dtype, device) != candding::registry::Support::Unsupported)
    .unwrap_or(true)
}

/// Reads `rerank.safetensors`/`rerank_meta.json` — its own filenames, distinct from `reference.safetensors`/
/// `meta.json` and `multi_vector.safetensors`/`multi_vector_meta.json`, the same one-fixture-shape-per-name
/// convention every output kind in this fixture directory already follows.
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

/// Parses one `rerank_meta.json`, panicking with `fixture` in the message when it does not parse — a missing
/// `half_precision_max_abs`, `empty_tokens` or `long_tokens` among the reasons — or when its reference is not
/// float32.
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

/// Every golden test loads its fixture through `load_rerank_reference`, so this runs before any of them — the
/// rerank counterpart of `multi_vector::assert_head_matches_registry`, checking all three of `head`,
/// `score_activation` and `input` rather than only the first two, since Phase 5a's brief names the activation as
/// its central trap and the input, with its truncation policy, as a second, independently measured fact.
/// An id the rerank registry does not carry has nothing to compare against and passes, the same as every other
/// registry-drift guard in this suite.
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

/// The registry's head as a fixture records it: all it serializes but a logit-score head's `unembedding`. A fixture's
/// head is the `1_LogitScore/config.json` its reference scored with; the tie is the checkpoint's `config.json`, which
/// the generator checks against the descriptor before it scores and the load checks against the entry whenever a
/// golden module builds the model.
pub fn fixture_head(head: candding::RerankHead) -> serde_json::Value {
  let mut value = serde_json::to_value(head).expect("RerankHead always serializes");
  if let Some(fields) = value.as_object_mut() {
    fields.remove("unembedding");
  }
  value
}

/// Compares one score with its reference by absolute difference — the rerank counterpart of `multi_vector::
/// assert_multi_vector_row`, with no cosine column: a scalar has no direction to compare. Returns the difference
/// so `check_rerank_scores!` can report the worst pair a passing run actually measured, not only the ceiling it
/// cleared.
pub fn assert_score(label: &str, actual: f32, expected: f32, tol: &RerankTolerance) -> f32 {
  let diff = (actual - expected).abs();
  assert!(
    diff <= tol.max_abs,
    "{label}: actual {actual} expected {expected} diff {diff:e} (max {:e})",
    tol.max_abs
  );
  diff
}

/// Asserts that `row`, candding's scores for one query, ranks every pair of documents in the reference's order: a
/// document the reference scores higher must score strictly higher here, and only a pair the reference scores
/// exactly equal is exempt. `assert_score`'s ceiling alone guarantees that order only for documents more than
/// twice the ceiling apart; the F32 fixtures hold pairs closer than that (`.superpowers/sdd/phase-5a-review.md`,
/// M3).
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
