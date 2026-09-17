use std::collections::HashSet;
use std::ffi::OsStr;
use std::io::ErrorKind;

use anyhow::Result;
use anyhow::bail;
use candding::hub::cli::download_command;
use candding::hub::download_hint;
use candding::registry;
use candding::registry::sparse;
use candding::registry::weights_format;

use crate::cli::FetchArgs;

pub fn run(args: FetchArgs) -> Result<()> {
  let ids = resolve_targets(&args.target)?;
  if ids.is_empty() {
    bail!("no models match {}", args.target);
  }
  for id in ids {
    println!("fetching {id}");
    let revision = args.revision.as_deref();
    let format = weights_format(&id);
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

/// The ids one `fetch` argument names: a single id verbatim, or every id either registry lists under a
/// `phase:<n>` filter, deduplicated so an id both catalogs carry is still downloaded once. A sparse entry whose
/// head reads its own extra files from a second repository (`SparseDescriptor::head_source` —
/// `Qdrant/minicoil-v1`'s entry is the one today) adds that second id too, so `fetch phase:<n>` provisions
/// everything that phase's golden suite needs rather than only each entry's own encoder repository.
fn resolve_targets(target: &str) -> Result<Vec<String>> {
  match target.strip_prefix("phase:") {
    Some(phase) => {
      let phase: u8 = phase.parse()?;
      let dense = registry::by_phase(phase).into_iter().map(|d| d.id);
      let sparse_descriptors = sparse::by_phase(phase);
      let sparse = sparse_descriptors.iter().map(|d| d.id.clone());
      let head_sources = sparse_descriptors
        .iter()
        .filter_map(|d| d.head_source.clone());
      Ok(union_by_id(dense, sparse.chain(head_sources)))
    }
    None => Ok(vec![target.to_string()]),
  }
}

/// Concatenates two id sequences and drops any id the second repeats, keeping first-seen order — the shape a
/// caller needs when the dense and sparse registries both carry an id, `BAAI/bge-m3`'s today.
fn union_by_id(
  first: impl Iterator<Item = String>,
  second: impl Iterator<Item = String>,
) -> Vec<String> {
  let mut seen = HashSet::new();
  first
    .chain(second)
    .filter(|id| seen.insert(id.clone()))
    .collect()
}

#[cfg(test)]
mod tests {
  use super::*;

  /// `BAAI/bge-m3` is the concrete id this project's two catalogs both carry; without deduplication a phase
  /// filter naming both registries would queue it for download twice.
  #[test]
  fn union_by_id_keeps_a_shared_model_exactly_once() {
    let dense = vec![
      "intfloat/multilingual-e5-small".to_string(),
      "BAAI/bge-m3".to_string(),
    ];
    let sparse = vec![
      "BAAI/bge-m3".to_string(),
      "prithivida/Splade_PP_en_v1".to_string(),
    ];
    let merged = union_by_id(dense.into_iter(), sparse.into_iter());
    assert_eq!(
      merged,
      vec![
        "intfloat/multilingual-e5-small",
        "BAAI/bge-m3",
        "prithivida/Splade_PP_en_v1",
      ]
    );
  }

  /// `resolve_targets` is what `run` calls; phase 3 is carried by all four live sparse entries and by no dense
  /// one, so this proves the union reaches the sparse registry against the real catalog, not only a mock.
  /// `Qdrant/minicoil-v1` trails the list: it is nobody's own entry id, only `MINICOIL_V1`'s own `head_source`,
  /// so it is appended after every entry id rather than interleaved with them.
  #[test]
  fn resolve_targets_reaches_the_sparse_registry_for_phase_three() {
    assert_eq!(
      resolve_targets("phase:3").unwrap(),
      vec![
        "prithivida/Splade_PP_en_v1".to_string(),
        "BAAI/bge-m3".to_string(),
        "naver/splade-code-06B".to_string(),
        "jinaai/jina-embeddings-v2-small-en".to_string(),
        "Qdrant/minicoil-v1".to_string(),
      ]
    );
  }

  #[test]
  fn resolve_targets_passes_a_single_id_through_unchanged() {
    assert_eq!(
      resolve_targets("BAAI/bge-m3").unwrap(),
      vec!["BAAI/bge-m3".to_string()]
    );
  }
}
