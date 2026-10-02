use std::collections::HashSet;

use anyhow::Result;
use anyhow::bail;
use candding::WeightsFormat;
use candding::hub;
use candding::registry;
use candding::registry::multi_vector;
use candding::registry::rerank;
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
    let snapshot = hub::fetch(&id, revision.unwrap_or("main"), format)?;
    println!("{}", snapshot.display());
  }
  Ok(())
}

/// What `fetch` prints instead of downloading an entry with no weights, such as `Qdrant/bm25`, whose include
/// patterns are empty: an empty snapshot would read as a download that worked.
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

/// The `(id, pinned revision)` pairs one `fetch` argument names: the id itself, or every id of a phase in the four
/// catalogs once, with each sparse entry's `head_source` at the revision it pins.
fn resolve_targets(target: &str) -> Result<Vec<(String, Option<String>)>> {
  match target.strip_prefix("phase:") {
    Some(phase) => {
      let phase: u8 = phase.parse()?;
      let dense = registry::dense::by_phase(phase)
        .into_iter()
        .map(|d| (d.id, None));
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
      let with_multi_vector = union_by_id(dense_and_sparse.into_iter(), multi_vector);
      let rerank = rerank::by_phase(phase).into_iter().map(|d| (d.id, None));
      Ok(union_by_id(with_multi_vector.into_iter(), rerank))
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
mod tests;
