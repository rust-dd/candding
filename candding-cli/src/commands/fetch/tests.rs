use super::*;

/// `run`'s own real branch point: an id whose format is `NoWeights` never reaches `download_command` at all.
/// This checks the format lookup and the message directly rather than `run` itself, which shells out to a
/// real `hf` binary this test environment may not have — the same reason `union_by_id`/`resolve_targets` are
/// tested as free functions below rather than through `run`.
#[test]
fn qdrant_bm25_resolves_to_the_no_weights_format() {
  assert_eq!(weights_format("Qdrant/bm25"), WeightsFormat::NoWeights);
  assert_ne!(
    weights_format("prithivida/Splade_PP_en_v1"),
    WeightsFormat::NoWeights
  );
}

/// The message names the real entry point for the one id this applies to today, and says something still true
/// — "nothing to download" — without naming a specific replacement API for a hypothetical future id this
/// function was not written with in mind.
#[test]
fn no_weights_message_names_the_real_entry_point_for_bm25_and_stays_generic_otherwise() {
  let bm25 = no_weights_message("Qdrant/bm25");
  assert!(bm25.contains("nothing to download"), "{bm25}");
  assert!(bm25.contains("Bm25TextEmbedding"), "{bm25}");

  let other = no_weights_message("some/other-id");
  assert!(other.contains("nothing to download"), "{other}");
  assert!(!other.contains("Bm25TextEmbedding"), "{other}");
}

/// `BAAI/bge-m3` is the concrete id this project's two catalogs both carry; without deduplication a phase
/// filter naming both registries would queue it for download twice. Neither side pins a revision here, so the
/// kept entry's `None` says nothing about which side won — only that a repeat is dropped, not double-queued.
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

/// `resolve_targets` is what `run` calls; phase 3 is carried by all six live sparse entries and by no dense
/// one, so this proves the union reaches the sparse registry against the real catalog, not only a mock.
/// `Qdrant/minicoil-v1` trails the list: it is nobody's own entry id, only `MINICOIL_V1`'s own `head_source`,
/// so it is appended after every entry id rather than interleaved with them, and it is the one entry in this
/// list carrying a pinned revision rather than `None` — the exact commit `MINICOIL_V1::head_revision` names.
/// `bm42`'s own entry (`sentence-transformers/all-MiniLM-L6-v2`) names no `head_source` at all, so it
/// contributes only its own plain id in the main list, nothing to the trailing `head_source` tail. `Qdrant/bm25`
/// is in the main list too, in registration order, right where its own entry sits in `registry::sparse::
/// ENTRIES` — `resolve_targets` names every phase-3 id regardless of whether `run` will actually download
/// anything for it; `run`'s own tests, not this function's, cover what happens to that id next.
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

/// `Qdrant/minicoil-v1` named directly, not through `phase:3`, must still resolve `MINICOIL_V1::head_revision`
/// through `sparse::head_source_revision` — a second path to the same pin the phase-filter test above already
/// checks, and the one this test would miss if `resolve_targets`'s direct-id branch fell back to a bare `None`
/// the way it used to.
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

/// `resolve_targets` is what `run` calls; phase 4 is carried by all four live multi-vector entries and by no
/// dense or sparse one, so `fetch phase:4` used to bail with "no models match phase:4" before this milestone
/// unioned the multi-vector registry in — the concrete, live version of the gap this part fixes, not only a
/// hypothetical one. Order matches `registry::multi_vector::ENTRIES`: `BAAI/bge-m3`, then the two
/// Stanford-ColBERT-style checkpoints, then `jinaai/jina-colbert-v2` (Phase 4b Part 2). None of the four pins a
/// revision, the same `None` every dense and sparse entry with no `head_source` already carries.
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

/// Today's four registries never actually collide within one `phase:<n>` filter — dense stays at phases 0-2,
/// every sparse entry carries phase 3, every multi-vector entry phase 4, every rerank entry phase 5 — so
/// `resolve_targets` never has to deduplicate a real cross-registry repeat at any single phase number yet. That
/// is a fact about this catalog's current phase assignments, not a guarantee `resolve_targets` itself makes,
/// which is exactly why `union_by_id_across_four_lists_keeps_a_shared_model_exactly_once` below proves the
/// mechanism works against a synthetic case rather than resting on this one never coming up.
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

/// Composing `union_by_id` three times — dense with sparse, that with multi-vector, that with rerank — is what
/// `resolve_targets` itself does, so this proves the composition keeps an id every list repeats exactly once
/// rather than trusting the two-list primitive's own test to say anything about a third or fourth list.
#[test]
fn union_by_id_across_four_lists_keeps_a_shared_model_exactly_once() {
  let one = || vec![("BAAI/bge-m3".to_string(), None)].into_iter();
  let dense_and_sparse = union_by_id(one(), one());
  let with_multi_vector = union_by_id(dense_and_sparse.into_iter(), one());
  let all_four = union_by_id(with_multi_vector.into_iter(), one());
  assert_eq!(all_four, vec![("BAAI/bge-m3".to_string(), None)]);
}

/// Phase 5 is carried by the eight rerank entries alone, so `fetch phase:5` names exactly them, in registration
/// order, none pinned to a revision.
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
