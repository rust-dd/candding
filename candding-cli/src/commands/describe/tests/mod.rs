use super::*;

mod text;

#[test]
fn resolve_finds_a_sparse_only_id() {
  let resolved = resolve("prithivida/Splade_PP_en_v1").unwrap();
  assert!(resolved.dense.is_none());
  assert!(resolved.sparse.is_some());
  assert!(resolved.multi_vector.is_none());
}

#[test]
fn resolve_finds_a_dense_only_id() {
  let resolved = resolve("sentence-transformers/all-mpnet-base-v2").unwrap();
  assert!(resolved.dense.is_some());
  assert!(resolved.sparse.is_none());
  assert!(resolved.multi_vector.is_none());
}

#[test]
fn resolve_finds_a_multi_vector_only_id() {
  let resolved = resolve("colbert-ir/colbertv2.0").unwrap();
  assert!(resolved.dense.is_none());
  assert!(resolved.sparse.is_none());
  assert!(resolved.multi_vector.is_some());
}

#[test]
fn resolve_finds_an_id_registered_in_dense_and_sparse_but_not_multi_vector() {
  let resolved = resolve("sentence-transformers/all-MiniLM-L6-v2").unwrap();
  assert!(resolved.dense.is_some());
  assert!(resolved.sparse.is_some());
  assert!(resolved.multi_vector.is_none());
}

#[test]
fn resolve_finds_an_id_registered_in_all_three_catalogs() {
  let resolved = resolve("BAAI/bge-m3").unwrap();
  assert!(resolved.dense.is_some());
  assert!(resolved.sparse.is_some());
  assert!(resolved.multi_vector.is_some());
}

#[test]
fn unknown_id_error_names_all_four_registries_and_a_working_remedy() {
  assert!(resolve("nope/nothing").is_none());
  let message = not_registered("nope/nothing");
  assert!(message.contains("dense"), "{message}");
  assert!(message.contains("sparse"), "{message}");
  assert!(message.contains("multi-vector"), "{message}");
  assert!(message.contains("rerank"), "{message}");
  assert!(message.contains("candding list-models"), "{message}");
}

#[test]
fn resolve_finds_each_of_the_eight_rerank_ids() {
  for id in [
    "cross-encoder/ms-marco-MiniLM-L6-v2",
    "jinaai/jina-reranker-v1-tiny-en",
    "BAAI/bge-reranker-base",
    "BAAI/bge-reranker-v2-m3",
    "Qwen/Qwen3-Reranker-0.6B",
    "Qwen/Qwen3-Reranker-4B",
    "Qwen/Qwen3-Reranker-8B",
    "jinaai/jina-reranker-v2-base-multilingual",
  ] {
    let resolved = resolve(id).unwrap_or_else(|| panic!("{id} resolves"));
    assert_eq!(resolved.rerank.as_ref().map(|d| d.id.as_str()), Some(id));
    assert!(resolved.dense.is_none(), "{id}");
    assert!(resolved.sparse.is_none(), "{id}");
    assert!(resolved.multi_vector.is_none(), "{id}");
  }
}

#[test]
fn json_shape_rerank_only_is_flat_with_the_rerank_fields() {
  let resolved = resolve("jinaai/jina-reranker-v1-tiny-en").unwrap();
  let value = describe_json(&resolved).unwrap();
  assert_eq!(value["id"], "jinaai/jina-reranker-v1-tiny-en");
  assert_eq!(value["score_activation"], "sigmoid");
  assert_eq!(
    value["input"],
    serde_json::json!({"kind": "pair", "truncation": "longest_first"})
  );
  assert_eq!(value["alibi_variant"], "halved_interpolated_tail");
  assert!(value.get("dtype_backends").is_some());
  for absent in [
    "pooling",
    "vocab_size",
    "projection_out",
    "dense",
    "sparse",
    "multi_vector",
    "rerank",
  ] {
    assert!(value.get(absent).is_none(), "{absent}");
  }
  let ms_marco = describe_json(&resolve("cross-encoder/ms-marco-MiniLM-L6-v2").unwrap()).unwrap();
  assert_eq!(ms_marco["alibi_variant"], serde_json::Value::Null);
}

#[test]
fn json_shape_dense_only_is_flat_with_no_sparse_or_multi_vector_key() {
  let resolved = resolve("sentence-transformers/all-mpnet-base-v2").unwrap();
  let value = describe_json(&resolved).unwrap();
  assert_eq!(value["id"], "sentence-transformers/all-mpnet-base-v2");
  assert!(value.get("pooling").is_some());
  assert!(value.get("default_max_length").is_some());
  assert!(value.get("sparse").is_none());
  assert!(value.get("multi_vector").is_none());
  assert!(value.get("dense").is_none());
  assert!(value.get("rerank").is_none());
}

#[test]
fn json_shape_sparse_only_is_flat_with_no_dense_or_multi_vector_fields() {
  let resolved = resolve("prithivida/Splade_PP_en_v1").unwrap();
  let value = describe_json(&resolved).unwrap();
  assert_eq!(value["id"], "prithivida/Splade_PP_en_v1");
  assert!(value.get("head").is_some());
  assert!(value.get("vocab_size").is_some());
  assert!(value.get("pooling").is_none());
  assert!(value.get("dense").is_none());
  assert!(value.get("multi_vector").is_none());
  assert!(value.get("dtypes").is_none(), "the flat field is gone");
  assert_eq!(value["dtype_backends"]["f16"]["cpu"], "unsupported");
  assert_eq!(value["dtype_backends"]["f32"]["cpu"], "verified");
}

#[test]
fn json_shape_multi_vector_only_is_flat_with_no_dense_or_sparse_fields() {
  let resolved = resolve("colbert-ir/colbertv2.0").unwrap();
  let value = describe_json(&resolved).unwrap();
  assert_eq!(value["id"], "colbert-ir/colbertv2.0");
  assert!(value.get("projection_out").is_some());
  assert!(value.get("score_reduction").is_some());
  assert!(value.get("pooling").is_none());
  assert!(value.get("vocab_size").is_none());
  assert!(value.get("dense").is_none());
  assert!(value.get("sparse").is_none());
  assert!(value.get("dtypes").is_none(), "the flat field is gone");
  assert_eq!(value["dtype_backends"]["f16"]["metal"], "verified");
  assert_eq!(value["dtype_backends"]["bf16"]["cpu"], "unsupported");
}

#[test]
fn json_shape_for_a_computed_entry_names_no_family_and_no_real_weights_format() {
  let resolved = resolve("Qdrant/bm25").unwrap();
  let value = describe_json(&resolved).unwrap();
  assert_eq!(value["id"], "Qdrant/bm25");
  assert_eq!(value["family"], serde_json::Value::Null);
  assert_eq!(value["weights"], "no_weights");
  assert_eq!(value["computation"], "computed");
  assert_eq!(value["vocab_size"], 0);
  assert!(value.get("multi_vector").is_none());
}

#[test]
fn json_shape_all_three_keeps_dense_at_top_level_and_nests_sparse_and_multi_vector() {
  let resolved = resolve("BAAI/bge-m3").unwrap();
  let value = describe_json(&resolved).unwrap();
  assert_eq!(value["id"], "BAAI/bge-m3");
  assert!(value.get("pooling").is_some());
  assert!(value.get("normalize").is_some());
  assert!(value.get("default_max_length").is_some());
  let sparse = value
    .get("sparse")
    .expect("sparse key present for a triple-registered id");
  assert_eq!(sparse["id"], "BAAI/bge-m3");
  assert!(sparse.get("head").is_some());
  assert!(sparse.get("vocab_size").is_some());
  assert!(sparse.get("pooling").is_none());
  let multi_vector = value
    .get("multi_vector")
    .expect("multi_vector key present for a triple-registered id");
  assert_eq!(multi_vector["id"], "BAAI/bge-m3");
  assert_eq!(multi_vector["keeps_cls_row"], false);
  assert_eq!(multi_vector["score_reduction"], "mean_by_query_length");
  assert!(multi_vector.get("vocab_size").is_none());
  assert!(multi_vector.get("pooling").is_none());
  assert!(value.get("rerank").is_none());
}
