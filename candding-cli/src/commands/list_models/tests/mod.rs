use candding::registry;
use candding::registry::multi_vector;
use candding::registry::rerank;
use candding::registry::sparse;

use super::catalogs;
use super::json_value;

mod rerank_guards;
mod text;

fn unfiltered() -> serde_json::Value {
  let all = catalogs(None);
  json_value(&all.dense, &all.sparse, &all.multi_vector, &all.rerank).unwrap()
}

fn at_phase(phase: u8) -> serde_json::Value {
  let at = catalogs(Some(phase));
  json_value(&at.dense, &at.sparse, &at.multi_vector, &at.rerank).unwrap()
}

#[test]
fn bm25_is_reachable_through_the_sparse_registry_for_phase_three() {
  assert!(sparse::by_phase(3).iter().any(|d| d.id == "Qdrant/bm25"));
}

#[test]
fn bge_m3_is_reachable_through_the_multi_vector_registry_for_phase_four() {
  assert!(
    multi_vector::by_phase(4)
      .iter()
      .any(|d| d.id == "BAAI/bge-m3")
  );
}

#[test]
fn json_value_keeps_each_catalog_as_its_own_top_level_array() {
  let value = unfiltered();
  assert_eq!(
    value["dense"].as_array().unwrap().len(),
    registry::dense::all().len()
  );
  assert_eq!(
    value["sparse"].as_array().unwrap().len(),
    sparse::all().len()
  );
  assert_eq!(
    value["multi_vector"].as_array().unwrap().len(),
    multi_vector::all().len()
  );
  assert_eq!(
    value["rerank"].as_array().unwrap().len(),
    rerank::all().len()
  );
  assert_eq!(value.as_object().unwrap().len(), 4);
}

#[test]
fn json_value_dense_array_never_carries_a_sparse_only_id() {
  let value = unfiltered();
  let dense_ids: Vec<&str> = value["dense"]
    .as_array()
    .unwrap()
    .iter()
    .map(|d| d["id"].as_str().unwrap())
    .collect();
  assert!(!dense_ids.contains(&"prithivida/Splade_PP_en_v1"));
  assert!(!dense_ids.contains(&"Qdrant/bm25"));
}

#[test]
fn json_value_dense_array_never_carries_a_multi_vector_only_id() {
  let value = unfiltered();
  let dense_ids: Vec<&str> = value["dense"]
    .as_array()
    .unwrap()
    .iter()
    .map(|d| d["id"].as_str().unwrap())
    .collect();
  assert!(!dense_ids.contains(&"colbert-ir/colbertv2.0"));
  assert!(!dense_ids.contains(&"answerdotai/answerai-colbert-small-v1"));
}

#[test]
fn json_value_sparse_array_never_carries_a_multi_vector_only_id() {
  let value = unfiltered();
  let sparse_ids: Vec<&str> = value["sparse"]
    .as_array()
    .unwrap()
    .iter()
    .map(|d| d["id"].as_str().unwrap())
    .collect();
  assert!(!sparse_ids.contains(&"colbert-ir/colbertv2.0"));
  assert!(!sparse_ids.contains(&"answerdotai/answerai-colbert-small-v1"));
}

#[test]
fn json_value_multi_vector_array_never_carries_a_dense_only_id() {
  let value = unfiltered();
  let multi_vector_ids: Vec<&str> = value["multi_vector"]
    .as_array()
    .unwrap()
    .iter()
    .map(|d| d["id"].as_str().unwrap())
    .collect();
  assert!(!multi_vector_ids.contains(&"BAAI/bge-small-en-v1.5"));
}

#[test]
fn json_value_multi_vector_array_never_carries_a_sparse_only_id() {
  let value = unfiltered();
  let multi_vector_ids: Vec<&str> = value["multi_vector"]
    .as_array()
    .unwrap()
    .iter()
    .map(|d| d["id"].as_str().unwrap())
    .collect();
  assert!(!multi_vector_ids.contains(&"Qdrant/bm25"));
}

#[test]
fn json_value_renders_bm25_as_honestly_as_describe_does() {
  let value = unfiltered();
  let bm25 = value["sparse"]
    .as_array()
    .unwrap()
    .iter()
    .find(|d| d["id"] == "Qdrant/bm25")
    .expect("Qdrant/bm25 is a registered sparse entry");
  assert_eq!(bm25["family"], serde_json::Value::Null);
  assert_eq!(bm25["weights"], "no_weights");
  assert_eq!(bm25["computation"], "computed");
  assert_eq!(bm25["vocab_size"], 0);
}

#[test]
fn json_value_applies_the_same_phase_filter_to_every_catalog_at_phase_three() {
  let value = at_phase(3);
  assert!(value["dense"].as_array().unwrap().is_empty());
  assert!(value["multi_vector"].as_array().unwrap().is_empty());
  assert!(value["rerank"].as_array().unwrap().is_empty());
  assert_eq!(
    value["sparse"].as_array().unwrap().len(),
    sparse::by_phase(3).len()
  );
}

#[test]
fn json_value_applies_the_same_phase_filter_to_every_catalog_at_phase_four() {
  let value = at_phase(4);
  assert!(value["dense"].as_array().unwrap().is_empty());
  assert!(value["sparse"].as_array().unwrap().is_empty());
  assert!(value["rerank"].as_array().unwrap().is_empty());
  assert_eq!(
    value["multi_vector"].as_array().unwrap().len(),
    multi_vector::by_phase(4).len()
  );
}

#[test]
fn json_value_multi_vector_array_renders_bge_m3s_measured_shape() {
  let value = unfiltered();
  let bge_m3 = value["multi_vector"]
    .as_array()
    .unwrap()
    .iter()
    .find(|d| d["id"] == "BAAI/bge-m3")
    .expect("BAAI/bge-m3 is a registered multi-vector entry");
  assert_eq!(bge_m3["keeps_cls_row"], false);
  assert_eq!(bge_m3["score_reduction"], "mean_by_query_length");
  assert_eq!(bge_m3["projection_out"], 1024);
  assert!(bge_m3.get("vocab_size").is_none());
  assert!(bge_m3.get("dim").is_none());
}
