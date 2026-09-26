//! The head half of `assert_registry_matches`: a fixture's head must be the registry entry's, as the fixture records
//! it, or the fixture fails before any score is compared.

use super::*;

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

/// A logit-score fixture records the head's kind and token ids and not its unembedding, which the load checks against
/// the checkpoint: that head agrees with `Qwen/Qwen3-Reranker-0.6B`'s entry, and one that carries the tie or other
/// ids does not.
#[test]
fn a_logit_score_fixture_head_is_the_registry_head_without_its_unembedding() {
  let prompt = serde_json::json!({"kind": "prompt", "template": "qwen3_reranker",
    "default_instruction": "Given a web search query, retrieve relevant passages that answer the query"});
  let meta = |head: serde_json::Value| {
    let mut meta = meta_for("logit_score", "identity", "longest_first");
    meta.model_id = "Qwen/Qwen3-Reranker-0.6B".to_string();
    meta.head = head;
    meta.input = prompt.clone();
    meta
  };
  let ids =
    serde_json::json!({"kind": "logit_score", "true_token_id": 9693, "false_token_id": 2152});
  assert_registry_matches(&meta(ids));
  for head in [
    serde_json::json!({"kind": "logit_score", "true_token_id": 9693, "false_token_id": 2152, "unembedding": "tied"}),
    serde_json::json!({"kind": "logit_score", "true_token_id": 2152, "false_token_id": 9693}),
  ] {
    let panicked = std::panic::catch_unwind(|| assert_registry_matches(&meta(head.clone())));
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
