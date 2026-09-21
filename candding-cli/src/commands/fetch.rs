use std::collections::HashSet;
use std::ffi::OsStr;
use std::io::ErrorKind;

use anyhow::Result;
use anyhow::bail;
use candding::WeightsFormat;
use candding::hub::cli::download_command;
use candding::hub::download_hint;
use candding::registry;
use candding::registry::multi_vector;
use candding::registry::sparse;
use candding::registry::weights_format;

use crate::cli::FetchArgs;

pub fn run(args: FetchArgs) -> Result<()> {
  let targets = resolve_targets(&args.target)?;
  if targets.is_empty() {
    bail!("no models match {}", args.target);
  }
  for (id, pinned_revision) in targets {
    let format = weights_format(&id);
    if format == WeightsFormat::NoWeights {
      println!("{}", no_weights_message(&id));
      continue;
    }
    println!("fetching {id}");
    let revision = args.revision.as_deref().or(pinned_revision.as_deref());
    let status = match download_command(OsStr::new("hf"), &id, revision, false, format).status() {
      Ok(status) => status,
      Err(e) if e.kind() == ErrorKind::NotFound => {
        let hint = download_hint(&id, revision.unwrap_or("main"), format);
        bail!("{}", candding::CanddingError::HfCliMissing { hint });
      }
      Err(e) => return Err(e.into()),
    };
    if !status.success() {
      bail!("hf download {id} failed with {status}");
    }
  }
  Ok(())
}

/// What `fetch` says instead of shelling out to `hf download` for an entry with no weights
/// (`registry::sparse::SparseComputation::Computed`, `Qdrant/bm25` today): not a silent success, which would
/// misreport "there is nothing here" as "the download worked," and not the confusing failure a real `hf download`
/// call would produce for a repository whose one file this port reads is already compiled into the binary
/// (`WeightsFormat::NoWeights`'s own include patterns are empty, so a real call would report zero files matched
/// rather than erroring, which reads like a bug in the fetch rather than a correct description of this entry).
fn no_weights_message(id: &str) -> String {
  let entry_point = if id.eq_ignore_ascii_case("Qdrant/bm25") {
    " — embed with Bm25TextEmbedding::builder() directly, which needs no fetch either"
  } else {
    ""
  };
  format!(
    "{id} has no weights to fetch: it computes its output from stemmed, hashed text with no tensor, device or checkpoint, so there is nothing to download{entry_point}"
  )
}

/// The ids one `fetch` argument names, each paired with the revision its own registry entry pins it to (`None`
/// for every id with no such pin, which `run` then resolves at `--revision` if the caller passed one, or at the
/// `hf` CLI's own default otherwise): a single id verbatim, checked against `sparse::head_source_revision` in
/// case it names a `head_source` directly rather than through a `phase:<n>` filter, or every id any of the three
/// registries lists under such a filter, deduplicated so an id more than one catalog carries is still
/// downloaded once. A sparse entry whose head reads its own extra files from a second repository
/// (`SparseDescriptor::head_source` — `Qdrant/minicoil-v1`'s entry is the one today) adds that second id too,
/// carrying `head_revision` alongside it, so `fetch phase:<n>` provisions everything that phase's golden suite
/// needs, pinned the same way `SparseTextEmbeddingBuilder::build`'s own `resolve_minicoil_side` pins it, rather
/// than only each entry's own encoder repository at whatever `main` happens to hold today. The multi-vector
/// registry carries no `head_source` of its own (`registry::multi_vector::entry`'s own doc: every checkpoint
/// this phase's facts file measured keeps its projection in the same repository as its encoder), so its own ids
/// need no third `head_sources`-style chain, only a plain id list unioned in beside the other two.
fn resolve_targets(target: &str) -> Result<Vec<(String, Option<String>)>> {
  match target.strip_prefix("phase:") {
    Some(phase) => {
      let phase: u8 = phase.parse()?;
      let dense = registry::by_phase(phase).into_iter().map(|d| (d.id, None));
      let sparse_descriptors = sparse::by_phase(phase);
      let sparse = sparse_descriptors.iter().map(|d| (d.id.clone(), None));
      let head_sources = sparse_descriptors.iter().filter_map(|d| {
        d.head_source
          .clone()
          .map(|id| (id, d.head_revision.clone()))
      });
      let dense_and_sparse = union_by_id(dense, sparse.chain(head_sources));
      let multi_vector = multi_vector::by_phase(phase)
        .into_iter()
        .map(|d| (d.id, None));
      Ok(union_by_id(dense_and_sparse.into_iter(), multi_vector))
    }
    None => {
      let pinned = sparse::head_source_revision(target).map(str::to_string);
      Ok(vec![(target.to_string(), pinned)])
    }
  }
}

/// Concatenates two `(id, revision)` sequences and drops any entry whose id the second repeats, keeping the
/// first-seen entry's own revision — the shape a caller needs when the dense and sparse registries both carry an
/// id, `BAAI/bge-m3`'s today, neither of which pins one anyway.
fn union_by_id(
  first: impl Iterator<Item = (String, Option<String>)>,
  second: impl Iterator<Item = (String, Option<String>)>,
) -> Vec<(String, Option<String>)> {
  let mut seen = HashSet::new();
  first
    .chain(second)
    .filter(|(id, _)| seen.insert(id.clone()))
    .collect()
}

#[cfg(test)]
mod tests {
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

  /// Today's three registries never actually collide within one `phase:<n>` filter — dense stays at phases 0-2,
  /// every sparse entry carries phase 3, every multi-vector entry carries phase 4 — so `resolve_targets` never
  /// has to deduplicate a real cross-registry repeat at any single phase number yet. That is a fact about this
  /// catalog's current phase assignments, not a guarantee `resolve_targets` itself makes, which is exactly why
  /// `union_by_id_across_three_lists_keeps_a_shared_model_exactly_once` below proves the mechanism works against
  /// a synthetic case rather than resting on this one never coming up.
  #[test]
  fn dense_sparse_and_multi_vector_phases_do_not_overlap_today() {
    for phase in 0..=2u8 {
      assert!(sparse::by_phase(phase).is_empty(), "phase {phase}");
      assert!(multi_vector::by_phase(phase).is_empty(), "phase {phase}");
    }
    assert!(registry::by_phase(3).is_empty());
    assert!(multi_vector::by_phase(3).is_empty());
    assert!(registry::by_phase(4).is_empty());
    assert!(sparse::by_phase(4).is_empty());
  }

  /// `BAAI/bge-m3` is the concrete id this project's three catalogs all carry; composing `union_by_id` twice —
  /// once for dense-and-sparse, once more for the result against multi-vector — is what `resolve_targets` itself
  /// does, so this proves that composition keeps a triply-shared id exactly once rather than trusting the
  /// two-list primitive's own test to say anything about a third list.
  #[test]
  fn union_by_id_across_three_lists_keeps_a_shared_model_exactly_once() {
    let dense = vec![("BAAI/bge-m3".to_string(), None)];
    let sparse = vec![("BAAI/bge-m3".to_string(), None)];
    let multi_vector = vec![("BAAI/bge-m3".to_string(), None)];
    let dense_and_sparse = union_by_id(dense.into_iter(), sparse.into_iter());
    let all_three = union_by_id(dense_and_sparse.into_iter(), multi_vector.into_iter());
    assert_eq!(all_three, vec![("BAAI/bge-m3".to_string(), None)]);
  }
}
