//! Guards for the fourth catalog's `--json` array, in both directions: the rerank array carries only rerank rows,
//! and no other array carries one.

use candding::registry::rerank;

use super::super::json_value;
use super::at_phase;
use super::unfiltered;

fn ids(value: &serde_json::Value, key: &str) -> Vec<String> {
  value[key]
    .as_array()
    .unwrap()
    .iter()
    .map(|d| d["id"].as_str().unwrap().to_string())
    .collect()
}

/// `BAAI/bge-small-en-v1.5` is registered only in the dense catalog, so listing every catalog never puts it in the
/// rerank array.
#[test]
fn json_value_rerank_array_never_carries_a_dense_only_id() {
  let value = unfiltered();
  assert!(!ids(&value, "rerank").contains(&"BAAI/bge-small-en-v1.5".to_string()));
}

/// `cross-encoder/ms-marco-MiniLM-L6-v2` is registered only in the rerank catalog, so it may appear in no other
/// catalog's array, each of which states its own count elsewhere in this repository.
#[test]
fn json_value_no_other_array_carries_a_rerank_only_id() {
  let value = unfiltered();
  for key in ["dense", "sparse", "multi_vector"] {
    assert!(
      !ids(&value, key).contains(&"cross-encoder/ms-marco-MiniLM-L6-v2".to_string()),
      "{key}"
    );
  }
}

/// Phase 5 is the rerank catalog's alone, selected the way `run` selects it: eight rerank rows, every other array
/// empty.
#[test]
fn phase_five_selects_the_eight_rerank_rows_and_nothing_else() {
  let value = at_phase(5);
  assert_eq!(
    ids(&value, "rerank"),
    vec![
      "cross-encoder/ms-marco-MiniLM-L6-v2",
      "jinaai/jina-reranker-v1-tiny-en",
      "BAAI/bge-reranker-base",
      "BAAI/bge-reranker-v2-m3",
      "Qwen/Qwen3-Reranker-0.6B",
      "Qwen/Qwen3-Reranker-4B",
      "Qwen/Qwen3-Reranker-8B",
      "jinaai/jina-reranker-v2-base-multilingual",
    ]
  );
  for key in ["dense", "sparse", "multi_vector"] {
    assert!(value[key].as_array().unwrap().is_empty(), "{key}");
  }
}

/// The rerank array is the registry's own serialization of every `RerankDescriptor`, field for field.
#[test]
fn json_value_rerank_array_carries_every_descriptor_field_unrewritten() {
  let value = json_value(&[], &[], &[], &rerank::all()).unwrap();
  assert_eq!(
    value["rerank"],
    serde_json::to_value(rerank::all()).unwrap()
  );
  let jina = &value["rerank"][1];
  assert_eq!(jina["alibi_variant"], "halved_interpolated_tail");
  assert_eq!(jina["score_activation"], "sigmoid");
  assert_eq!(value["rerank"][0]["alibi_variant"], serde_json::Value::Null);
}
