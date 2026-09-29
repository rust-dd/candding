use super::*;

mod text;

/// `prithivida/Splade_PP_en_v1` is registered only in the sparse catalog; `resolve` must find it there rather
/// than reporting no hit just because the dense lookup alone would miss it — the bug this command's sparse
/// support fixed, pinned here against a regression from the three-catalog struct it now returns.
#[test]
fn resolve_finds_a_sparse_only_id() {
  let resolved = resolve("prithivida/Splade_PP_en_v1").unwrap();
  assert!(resolved.dense.is_none());
  assert!(resolved.sparse.is_some());
  assert!(resolved.multi_vector.is_none());
}

/// A model no sparse or multi-vector head has been built for resolves as dense alone — the case `describe`
/// already handled correctly before either registry existed, pinned here against a regression from either one.
#[test]
fn resolve_finds_a_dense_only_id() {
  let resolved = resolve("sentence-transformers/all-mpnet-base-v2").unwrap();
  assert!(resolved.dense.is_some());
  assert!(resolved.sparse.is_none());
  assert!(resolved.multi_vector.is_none());
}

/// `colbert-ir/colbertv2.0` is registered only in the multi-vector catalog — the exact gap this milestone
/// fixes, the shape `resolve_finds_a_sparse_only_id` above already pins for the second catalog.
#[test]
fn resolve_finds_a_multi_vector_only_id() {
  let resolved = resolve("colbert-ir/colbertv2.0").unwrap();
  assert!(resolved.dense.is_none());
  assert!(resolved.sparse.is_none());
  assert!(resolved.multi_vector.is_some());
}

/// `sentence-transformers/all-MiniLM-L6-v2` is a verified dense entry and `Bm42`'s own sparse entry, but no
/// multi-vector head has been built for it: the two-of-three case `Resolved`'s three independent `Option`s have
/// to get right without a dedicated variant naming it, unlike the enum this struct replaced.
#[test]
fn resolve_finds_an_id_registered_in_dense_and_sparse_but_not_multi_vector() {
  let resolved = resolve("sentence-transformers/all-MiniLM-L6-v2").unwrap();
  assert!(resolved.dense.is_some());
  assert!(resolved.sparse.is_some());
  assert!(resolved.multi_vector.is_none());
}

/// `BAAI/bge-m3` is one set of encoder weights behind three independently statused catalog entries; the spec
/// calls this the normal case, not an error, so all three must resolve `Some` at once rather than any one
/// winning over the other two.
#[test]
fn resolve_finds_an_id_registered_in_all_three_catalogs() {
  let resolved = resolve("BAAI/bge-m3").unwrap();
  assert!(resolved.dense.is_some());
  assert!(resolved.sparse.is_some());
  assert!(resolved.multi_vector.is_some());
}

/// The message names every catalog `resolve` actually checks and a remedy that works for a miss in any of them.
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

/// Every rerank id is registered in the rerank catalog alone, so each resolves there and nowhere else.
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

/// A rerank-only id's JSON is the rerank descriptor's own fields at the top level: the score's activation, the
/// input and the stored alibi variant, none of the other catalogs' shape fields, and no nested catalog key.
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

/// A dense-only id's JSON is the dense descriptor's own fields at the top level, nothing nested under
/// `"sparse"`, `"multi_vector"` or `"dense"` — the shape `gen_reference.py`'s dense path has always read.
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

/// A sparse-only id's JSON is the sparse descriptor's own fields at the top level: still an `id` and a
/// `default_max_length` for `gen_reference.py --sparse`'s hand-authored-descriptor caller to eventually read,
/// but a `head` and `vocab_size` in place of the dense fields that make no sense for a head with no separate
/// pooling stage, and no `multi_vector` key nesting a catalog this id was never found in.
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

/// A multi-vector-only id's JSON is the multi-vector descriptor's own fields at the top level: still an `id`
/// and a `default_max_length`, but `projection_out` and `score_reduction` in place of the dense fields that
/// make no sense for a checkpoint with no separate pooling stage, and no `dense`/`sparse` key nesting a catalog
/// this id was never found in.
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

/// `Qdrant/bm25`'s JSON tells the truth about a `Computed` entry rather than printing a value that reads as
/// verified: `family` is JSON `null`, not a guessed architecture; `weights` is the literal string
/// `"no_weights"`, not one of the three real file formats; `computation` itself is present and says
/// `"computed"`, the one key every consumer can branch on directly rather than re-deriving this shape from
/// `weights` alone. `Qdrant/bm25` has no multi-vector head either, so no `multi_vector` key appears.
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

/// `BAAI/bge-m3`'s JSON keeps the dense descriptor at the top level — the exact contract `just golden
/// BAAI/bge-m3` depends on, since `gen_reference.py`'s dense path reads `desc["id"]`, `desc["pooling"]` and
/// `desc["normalize"]` there — and adds the sparse and multi-vector descriptors under their own `"sparse"`/
/// `"multi_vector"` keys rather than wrapping every side under three named sections, which would have broken
/// that same consumer. `keeps_cls_row` and `score_reduction` are the two facts this milestone's own brief
/// singles out as the ones bge-m3 disagrees with the two Stanford-ColBERT-style checkpoints on, so this pins
/// bge-m3's own measured values rather than only checking the key is present.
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
