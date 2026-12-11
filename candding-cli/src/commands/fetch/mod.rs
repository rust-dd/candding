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

/// Printed instead of fetching an entry with no weights: an empty snapshot would read as a download that worked.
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

/// One id, or each id of a phase once, plus every sparse entry's `head_source` at its pinned revision.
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
      let id = registry::canonical_id(target).unwrap_or(target);
      let pinned = sparse::head_source_revision(id).map(str::to_string);
      Ok(vec![(id.to_string(), pinned)])
    }
  }
}

/// Drops ids already seen, so the first entry's revision wins.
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
