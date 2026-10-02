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
/// case it names a `head_source` directly rather than through a `phase:<n>` filter, or every id any of the four
/// registries lists under such a filter, deduplicated so an id more than one catalog carries is still
/// downloaded once. A sparse entry whose head reads its own extra files from a second repository
/// (`SparseDescriptor::head_source` — `Qdrant/minicoil-v1`'s entry is the one today) adds that second id too,
/// carrying `head_revision` alongside it, so `fetch phase:<n>` provisions everything that phase's golden suite
/// needs, pinned the same way `SparseTextEmbeddingBuilder::build`'s own `resolve_minicoil_side` pins it, rather
/// than only each entry's own encoder repository at whatever `main` happens to hold today. The multi-vector and
/// rerank registries carry no `head_source` of their own (every checkpoint either measured keeps its head in the
/// same repository as its encoder), so their ids need no `head_sources`-style chain, only a plain id list each,
/// unioned in after the other two in that order.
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
