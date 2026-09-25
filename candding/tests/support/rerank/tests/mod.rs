//! `assert_registry_matches`'s own drift guard — the trap this milestone's own brief names by name, checked here
//! in isolation rather than only through a real fixture: a fixture whose `score_activation` disagrees with the
//! registry must fail loudly, not silently compare against the wrong formula's output. Mirrors
//! `multi_vector::tests`' own focus on `assert_multi_vector_row` in isolation from a real fixture file.

use super::*;

mod counts;
mod descriptors;
mod half;

/// A meta for `cross-encoder/ms-marco-MiniLM-L6-v2` whose head is of kind `head` and whose input is a pair cut by
/// `truncation`.
fn meta_for(head: &str, score_activation: &str, truncation: &str) -> RerankMeta {
  RerankMeta {
    model_id: "cross-encoder/ms-marco-MiniLM-L6-v2".to_string(),
    head: serde_json::json!({"kind": head}),
    score_activation: score_activation.to_string(),
    input: serde_json::json!({"kind": "pair", "truncation": truncation}),
    max_length: 512,
    n_inputs: 9,
    dtype: "float32".to_string(),
    empty_tokens: 3,
    long_tokens: 512,
    pair_tokens: Vec::new(),
    sample_pair: SamplePair {
      query: 0,
      document: 0,
      ids: Vec::new(),
    },
    prompt: None,
    truncated_pairs: Vec::new(),
    half_precision_max_abs: serde_json::from_str(HALF).expect("HALF parses"),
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

/// The same guard for the input's truncation policy — the third per-checkpoint fact Phase 5a measured,
/// independent of the activation one above.
#[test]
#[should_panic(expected = "\"input\"")]
fn a_fixture_whose_truncation_policy_disagrees_with_the_registry_panics() {
  assert_registry_matches(&meta_for(
    "bert_pooler",
    "identity",
    "preserve_query_to_three_quarters",
  ));
}

/// A fixture whose head is another kind, or carries data the registry's head does not, fails the head guard.
#[test]
fn a_fixture_whose_head_disagrees_with_the_registry_panics() {
  for head in [
    serde_json::json!({"kind": "roberta_classification_head"}),
    serde_json::json!({"kind": "bert_pooler", "true_token_id": 9693, "false_token_id": 2152}),
    serde_json::json!("bert_pooler"),
  ] {
    let mut meta = meta_for("bert_pooler", "identity", "longest_first");
    meta.head = head.clone();
    let panicked = std::panic::catch_unwind(|| assert_registry_matches(&meta));
    let message = panic_message_of(panicked.expect_err("the guard must refuse it"));
    assert!(message.contains("\"head\""), "{head}: {message}");
  }
}

fn panic_message_of(payload: Box<dyn std::any::Any + Send>) -> String {
  payload
    .downcast_ref::<String>()
    .cloned()
    .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
    .unwrap_or_default()
}

/// A fixture whose input names another kind fails the same guard, whatever it carries beside the kind.
#[test]
#[should_panic(expected = "\"input\"")]
fn a_fixture_whose_input_kind_disagrees_with_the_registry_panics() {
  let mut meta = meta_for("bert_pooler", "identity", "longest_first");
  meta.input = serde_json::json!({"kind": "prompt", "truncation": "longest_first"});
  assert_registry_matches(&meta);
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

/// Panics as `assert_ranking` would, returning the message, or `None` when it passes.
fn ranking_failure(row: &[f32], reference: &[f32]) -> Option<String> {
  let (row, reference) = (row.to_vec(), reference.to_vec());
  std::panic::catch_unwind(move || assert_ranking("row", &row, &reference))
    .err()
    .map(|payload| {
      payload
        .downcast_ref::<String>()
        .cloned()
        .unwrap_or_default()
    })
}

/// The reference's order holds when every non-tied pair keeps its side, and a pair the reference ties exactly is
/// exempt whichever way candding orders it.
#[test]
fn assert_ranking_passes_the_reference_order_and_exempts_only_exact_ties() {
  let reference = [1.0, 2.0, 2.0, -1.0];
  assert_eq!(ranking_failure(&[1.1, 2.05, 1.95, -0.9], &reference), None);
  assert_eq!(ranking_failure(&[1.1, 1.95, 2.05, -0.9], &reference), None);
}

/// Two documents `4.1e-5` apart in the reference, `jinaai/jina-reranker-v1-tiny-en`'s closest non-tied pair (row 1,
/// `multilingual` and `empty`), swapped: each score moves by less than the F32 ceiling of `1e-4`, so `assert_score`
/// passes both, and only the ranking check fails.
#[test]
fn assert_ranking_fails_a_swap_the_f32_ceiling_lets_through() {
  let reference = [0.922_532_1, 0.922_573_3];
  let swapped = [reference[1], reference[0]];
  for (actual, expected) in swapped.iter().zip(reference) {
    assert_score("pair", *actual, expected, &RerankTolerance::F32_CPU);
  }
  let message = ranking_failure(&swapped, &reference).expect("the swap must fail");
  assert!(message.contains("documents 0 and 1"), "{message}");
}

/// A tie the reference does not have fails too: the reference orders the two documents, and equal scores leave
/// the order to input position.
#[test]
fn assert_ranking_fails_a_tie_the_reference_does_not_have() {
  assert!(ranking_failure(&[1.5, 1.5], &[1.0, 2.0]).is_some());
}

const FIXTURE: &str = "fixtures/org__example/rerank_meta.json";
const HALF: &str = r#"{"float16": {"cpu": 0.25, "mps": 0.125},
  "bfloat16": {"cpu": 0.5, "mps": null, "absent": {"mps": "torch had no MPS"}}}"#;

/// A complete `rerank_meta.json` carrying `half` as its `half_precision_max_abs`, or no such key for `None`.
fn meta_json(half: Option<&str>) -> String {
  let half = half.map_or(String::new(), |half| {
    format!(r#", "half_precision_max_abs": {half}"#)
  });
  format!(
    r#"{{"model_id": "org/example", "head": {{"kind": "bert_pooler"}}, "score_activation": "identity",
    "input": {{"kind": "pair", "truncation": "longest_first"}}, "max_length": 512, "n_inputs": 9, "dtype": "float32",
    "long_tokens": 512, "empty_tokens": 3, "pair_tokens": [[3]],
    "sample_pair": {{"query": 0, "document": 0, "ids": [101, 102, 102]}}{half}}}"#
  )
}

fn panic_message(parse: impl FnOnce() -> RerankMeta + std::panic::UnwindSafe) -> String {
  let payload = std::panic::catch_unwind(parse)
    .err()
    .expect("the meta must be refused");
  payload
    .downcast_ref::<String>()
    .cloned()
    .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
    .unwrap_or_default()
}

#[test]
fn a_complete_meta_parses_with_its_half_precision_figures() {
  let meta = parse_rerank_meta(FIXTURE, &meta_json(Some(HALF)));
  let absent = [("mps".to_string(), "torch had no MPS".to_string())];
  assert_eq!(
    meta.half_precision_max_abs,
    HalfPrecisionMaxAbs {
      float16: DeviceMaxAbs {
        cpu: Some(0.25),
        mps: Some(0.125),
        absent: Default::default(),
      },
      bfloat16: DeviceMaxAbs {
        cpu: Some(0.5),
        mps: None,
        absent: absent.into_iter().collect(),
      },
    }
  );
}

/// A fixture written before the generator measured the reference's half precision has nothing to derive a
/// ceiling from, so it must fail loudly and name itself rather than fall back to any value.
#[test]
fn a_meta_without_half_precision_max_abs_fails_naming_the_fixture() {
  let message = panic_message(|| parse_rerank_meta(FIXTURE, &meta_json(None)));
  assert!(message.contains(FIXTURE), "{message}");
  assert!(
    message.contains("missing field `half_precision_max_abs`"),
    "{message}"
  );
}

/// The `empty` and `long` self-pair counts are required too: a fixture without either fails to load and names
/// itself.
#[test]
fn a_meta_without_empty_or_long_tokens_fails_naming_the_fixture() {
  for (field, present) in [
    ("empty_tokens", r#", "empty_tokens": 3"#),
    ("long_tokens", r#""long_tokens": 512, "#),
  ] {
    let text = meta_json(Some(HALF)).replace(present, "");
    assert!(!text.contains(field), "{text}");
    let message = panic_message(|| parse_rerank_meta(FIXTURE, &text));
    assert!(message.contains(FIXTURE), "{message}");
    assert!(
      message.contains(&format!("missing field `{field}`")),
      "{message}"
    );
    assert!(message.contains("just golden-rerank"), "{message}");
  }
}

/// `null` says the generating machine had no MPS; a missing key says nothing, so it must not read the same.
#[test]
fn a_meta_without_an_mps_key_fails_rather_than_reading_as_no_mps() {
  let half = r#"{"float16": {"cpu": 0.25}, "bfloat16": {"cpu": 0.5, "mps": null}}"#;
  let message = panic_message(|| parse_rerank_meta(FIXTURE, &meta_json(Some(half))));
  assert!(message.contains(FIXTURE), "{message}");
  assert!(message.contains("missing field `mps`"), "{message}");
}

/// The half-precision figures are deviations from a float32 matrix, so a reference in any other dtype has
/// nothing they could be measured against.
#[test]
fn a_meta_whose_reference_is_not_float32_fails_naming_the_fixture() {
  let text = meta_json(Some(HALF)).replace(r#""dtype": "float32""#, r#""dtype": "bfloat16""#);
  let message = panic_message(|| parse_rerank_meta(FIXTURE, &text));
  assert!(message.contains(FIXTURE), "{message}");
  assert!(message.contains("must be float32"), "{message}");
}

/// Every committed rerank fixture carries the figures its F16 and BF16 ceilings derive from, checked in the
/// default test run rather than only once a golden module loads weights.
#[test]
fn every_committed_rerank_fixture_carries_its_half_precision_figures() {
  for descriptor in candding::registry::rerank::all() {
    let path = fixture_dir(&descriptor.id).join("rerank_meta.json");
    let text = fs::read_to_string(&path).expect("rerank_meta.json");
    let meta = parse_rerank_meta(&path.display().to_string(), &text);
    let half = &meta.half_precision_max_abs;
    for figures in [&half.float16, &half.bfloat16] {
      for figure in [figures.cpu, figures.mps].into_iter().flatten() {
        assert!(
          figure.is_finite() && figure > 0.0,
          "{}: {half:?}",
          descriptor.id
        );
      }
    }
  }
}
