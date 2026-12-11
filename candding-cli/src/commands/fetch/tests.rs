use super::*;

#[test]
fn qdrant_bm25_resolves_to_the_no_weights_format() {
  assert_eq!(weights_format("Qdrant/bm25"), WeightsFormat::NoWeights);
  assert_ne!(
    weights_format("prithivida/Splade_PP_en_v1"),
    WeightsFormat::NoWeights
  );
}

#[test]
fn no_weights_message_names_the_real_entry_point_for_bm25_and_stays_generic_otherwise() {
  let bm25 = no_weights_message("Qdrant/bm25");
  assert!(bm25.contains("nothing to download"), "{bm25}");
  assert!(bm25.contains("Bm25TextEmbedding"), "{bm25}");

  let other = no_weights_message("some/other-id");
  assert!(other.contains("nothing to download"), "{other}");
  assert!(!other.contains("Bm25TextEmbedding"), "{other}");
}

#[test]
fn union_by_id_keeps_a_shared_model_exactly_once() {
  let dense = vec![
    ("intfloat/multilingual-e5-small".to_string(), None),
    ("BAAI/bge-m3".to_string(), None),
  ];
  let sparse = vec![
    ("BAAI/bge-m3".to_string(), None),
    ("prithivida/Splade_PP_en_v1".to_string(), None),
  ];
  let merged = union_by_id(dense.into_iter(), sparse.into_iter());
  assert_eq!(
    merged,
    vec![
      ("intfloat/multilingual-e5-small".to_string(), None),
      ("BAAI/bge-m3".to_string(), None),
      ("prithivida/Splade_PP_en_v1".to_string(), None),
    ]
  );
}

#[test]
fn resolve_targets_reaches_the_sparse_registry_for_phase_three() {
  assert_eq!(
    resolve_targets("phase:3").unwrap(),
    vec![
      ("prithivida/Splade_PP_en_v1".to_string(), None),
      ("BAAI/bge-m3".to_string(), None),
      ("naver/splade-code-06B".to_string(), None),
      ("jinaai/jina-embeddings-v2-small-en".to_string(), None),
      ("sentence-transformers/all-MiniLM-L6-v2".to_string(), None),
      ("Qdrant/bm25".to_string(), None),
      (
        "Qdrant/minicoil-v1".to_string(),
        Some("4a7b05822a7a246d25778508593fff58fe574dfe".to_string())
      ),
    ]
  );
}

#[test]
fn resolve_targets_passes_a_single_id_through_unchanged() {
  assert_eq!(
    resolve_targets("BAAI/bge-m3").unwrap(),
    vec![("BAAI/bge-m3".to_string(), None)]
  );
}

#[test]
fn colpali_alias_fetches_the_full_retrieval_checkpoint() {
  assert_eq!(
    resolve_targets("VIDORE/colpali-v1.3").unwrap(),
    vec![("vidore/colpali-v1.3-merged".to_string(), None)]
  );
}

#[test]
fn resolve_targets_finds_a_head_sources_own_pin_when_named_directly() {
  assert_eq!(
    resolve_targets("Qdrant/minicoil-v1").unwrap(),
    vec![(
      "Qdrant/minicoil-v1".to_string(),
      Some("4a7b05822a7a246d25778508593fff58fe574dfe".to_string())
    )]
  );
}

#[test]
fn resolve_targets_reaches_the_multi_vector_registry_for_phase_four() {
  assert_eq!(
    resolve_targets("phase:4").unwrap(),
    vec![
      ("BAAI/bge-m3".to_string(), None),
      ("colbert-ir/colbertv2.0".to_string(), None),
      ("answerdotai/answerai-colbert-small-v1".to_string(), None),
      ("jinaai/jina-colbert-v2".to_string(), None),
    ]
  );
}

#[test]
fn the_four_registries_phases_do_not_overlap_today() {
  for phase in 0..=2u8 {
    assert!(sparse::by_phase(phase).is_empty(), "phase {phase}");
    assert!(multi_vector::by_phase(phase).is_empty(), "phase {phase}");
  }
  for phase in 0..=4u8 {
    assert!(rerank::by_phase(phase).is_empty(), "phase {phase}");
  }
  assert!(registry::dense::by_phase(3).is_empty());
  assert!(multi_vector::by_phase(3).is_empty());
  assert!(registry::dense::by_phase(4).is_empty());
  assert!(sparse::by_phase(4).is_empty());
  assert!(registry::dense::by_phase(5).is_empty());
  assert!(sparse::by_phase(5).is_empty());
  assert!(multi_vector::by_phase(5).is_empty());
}

#[test]
fn union_by_id_across_four_lists_keeps_a_shared_model_exactly_once() {
  let one = || vec![("BAAI/bge-m3".to_string(), None)].into_iter();
  let dense_and_sparse = union_by_id(one(), one());
  let with_multi_vector = union_by_id(dense_and_sparse.into_iter(), one());
  let all_four = union_by_id(with_multi_vector.into_iter(), one());
  assert_eq!(all_four, vec![("BAAI/bge-m3".to_string(), None)]);
}

#[test]
fn resolve_targets_reaches_the_rerank_registry_for_phase_five() {
  assert_eq!(
    resolve_targets("phase:5").unwrap(),
    vec![
      ("cross-encoder/ms-marco-MiniLM-L6-v2".to_string(), None),
      ("jinaai/jina-reranker-v1-tiny-en".to_string(), None),
      ("BAAI/bge-reranker-base".to_string(), None),
      ("BAAI/bge-reranker-v2-m3".to_string(), None),
      ("Qwen/Qwen3-Reranker-0.6B".to_string(), None),
      ("Qwen/Qwen3-Reranker-4B".to_string(), None),
      ("Qwen/Qwen3-Reranker-8B".to_string(), None),
      (
        "jinaai/jina-reranker-v2-base-multilingual".to_string(),
        None
      ),
    ]
  );
}
