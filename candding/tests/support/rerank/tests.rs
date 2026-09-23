//! `assert_registry_matches`'s own drift guard — the trap this milestone's own brief names by name, checked here
//! in isolation rather than only through a real fixture: a fixture whose `score_activation` disagrees with the
//! registry must fail loudly, not silently compare against the wrong formula's output. Mirrors
//! `multi_vector::tests`' own focus on `assert_multi_vector_row` in isolation from a real fixture file.

use super::*;

fn meta_for(head: &str, score_activation: &str, pair_truncation: &str) -> RerankMeta {
  RerankMeta {
    model_id: "cross-encoder/ms-marco-MiniLM-L6-v2".to_string(),
    head: head.to_string(),
    score_activation: score_activation.to_string(),
    pair_truncation: pair_truncation.to_string(),
    max_length: 512,
    n_inputs: 9,
    dtype: "float32".to_string(),
    empty_tokens: None,
    long_tokens: None,
    truncated_pairs: Vec::new(),
  }
}

/// `cross-encoder/ms-marco-MiniLM-L6-v2`'s own registered shape (`bert_pooler`/`identity`/`longest_first`)
/// matches a fixture that states exactly that — the ordinary, non-drifted case.
#[test]
fn a_fixture_that_agrees_with_the_registry_passes() {
  assert_registry_matches(&meta_for("bert_pooler", "identity", "longest_first"));
}

/// A fixture claiming `sigmoid` for a checkpoint the registry registers as `identity` must fail loudly — the
/// exact swap this milestone's own brief warns a wrong choice "does not fail, it just ranks differently,
/// silently" for the model itself; the fixture-versus-registry guard is what turns that into a loud failure here
/// instead.
#[test]
#[should_panic(expected = "score_activation")]
fn a_fixture_whose_activation_disagrees_with_the_registry_panics() {
  assert_registry_matches(&meta_for("bert_pooler", "sigmoid", "longest_first"));
}

/// The same guard for `pair_truncation` — the third per-checkpoint fact this milestone measures, independent of
/// the activation one above.
#[test]
#[should_panic(expected = "pair_truncation")]
fn a_fixture_whose_truncation_policy_disagrees_with_the_registry_panics() {
  assert_registry_matches(&meta_for(
    "bert_pooler",
    "identity",
    "preserve_query_to_three_quarters",
  ));
}

/// An id outside the rerank registry has nothing to compare against and passes, the same as every other
/// registry-drift guard in this suite (`multi_vector::assert_head_matches_registry`'s own identical rule).
#[test]
fn an_unregistered_id_passes_with_nothing_to_check() {
  let mut meta = meta_for("bert_pooler", "sigmoid", "preserve_query_to_three_quarters");
  meta.model_id = "org/definitely-not-registered".to_string();
  assert_registry_matches(&meta);
}

#[test]
fn assert_score_passes_within_tolerance_and_fails_outside_it() {
  let tol = RerankTolerance { max_abs: 1e-3 };
  assert_eq!(
    assert_score("ok", 1.0, 1.0005, &tol),
    (1.0_f32 - 1.0005).abs()
  );
  let result = std::panic::catch_unwind(|| assert_score("too far", 1.0, 2.0, &tol));
  assert!(result.is_err(), "a difference past max_abs must panic");
}
