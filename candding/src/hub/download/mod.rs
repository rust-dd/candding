//! Native downloads through hf-hub: list a revision's files, keep those the include patterns select, and fetch
//! each one into the hugging face cache.

mod failure;
#[cfg(test)]
mod tests;

use std::fs;
use std::path::PathBuf;

use failure::Step;
use hf_hub::HFClient;
use hf_hub::HFRepositorySync;
use hf_hub::HFResult;
use hf_hub::RepoTypeModel;
use hf_hub::repository::RepoTreeEntry;
use hf_hub::split_id;

use crate::error::CanddingError;
use crate::error::Result;
use crate::hub::HubConfig;
use crate::hub::cache;
use crate::hub::include_patterns;
use crate::hub::pattern;
use crate::registry::WeightsFormat;

/// Fetches the files `format` needs at `revision` that the snapshot lacks, and returns the snapshot directory.
pub fn fetch(
  config: &HubConfig,
  repo_id: &str,
  revision: &str,
  format: WeightsFormat,
) -> Result<PathBuf> {
  if config.offline {
    return cache::snapshot_dir(&config.cache, repo_id, revision).ok_or_else(|| {
      CanddingError::Offline {
        id: repo_id.to_string(),
      }
    });
  }
  if !valid_repo_id(repo_id) {
    return Err(CanddingError::RepositoryNotFound {
      id: repo_id.to_string(),
    });
  }
  let failed = |step| move |error| failure::map(step, error, repo_id, revision);
  let repo = repository(config, repo_id).map_err(failed(Step::Listing))?;
  let commit = repo
    .info()
    .revision(revision)
    .send()
    .map_err(failed(Step::Listing))?
    .sha
    .ok_or_else(|| CanddingError::DownloadFailed {
      id: repo_id.to_string(),
      reason: format!("the hub named no commit for revision `{revision}`"),
    })?;
  let files: Vec<String> = repo
    .list_tree()
    .revision(commit.as_str())
    .recursive(true)
    .send()
    .map_err(failed(Step::Listing))?
    .into_iter()
    .filter_map(|entry| match entry {
      RepoTreeEntry::File { path, .. } => Some(path),
      RepoTreeEntry::Directory { .. } => None,
    })
    .collect();
  let wanted = pattern::select(include_patterns(format), &files);
  tracing::info!(
    repo_id,
    revision,
    commit = commit.as_str(),
    files = wanted.len(),
    "downloading"
  );
  for file in wanted {
    tracing::debug!(repo_id, file, "fetching");
    repo
      .download_file()
      .filename(file)
      .revision(commit.as_str())
      .send()
      .map_err(failed(Step::File))?;
  }
  let repo_dir = config.cache.join(cache::repo_dir_name(repo_id));
  let snapshot = repo_dir.join("snapshots").join(&commit);
  fs::create_dir_all(&snapshot)?;
  // The ref comes last: without it `resolve` does not take an interrupted download for a complete snapshot.
  if revision != commit {
    let reference = repo_dir.join("refs").join(revision);
    if let Some(parent) = reference.parent() {
      fs::create_dir_all(parent)?;
    }
    fs::write(reference, &commit)?;
  }
  Ok(snapshot)
}

/// huggingface_hub's `validate_repo_id`, so a mistyped path such as `./name` is refused before the URL parser
/// drops its `.` and asks the hub for `name`.
pub(crate) fn valid_repo_id(id: &str) -> bool {
  let word = |c: char| c.is_alphanumeric() || c == '_';
  let parts: Vec<&str> = id.split('/').collect();
  parts.len() <= 2
    && parts.last().is_some_and(|name| name.chars().count() <= 96)
    && !id.contains("--")
    && !id.contains("..")
    && !id.ends_with(".git")
    && parts.iter().all(|part| {
      part.starts_with(word)
        && part.ends_with(word)
        && part.chars().all(|c| word(c) || c == '-' || c == '.')
    })
}

fn repository(config: &HubConfig, repo_id: &str) -> HFResult<HFRepositorySync<RepoTypeModel>> {
  let mut builder = HFClient::builder().cache_dir(config.cache.clone());
  if let Some(endpoint) = &config.endpoint {
    builder = builder.endpoint(endpoint.clone());
  }
  if let Some(token) = &config.token {
    builder = builder.token(token.clone());
  }
  let (owner, name) = split_id(repo_id);
  Ok(builder.build_sync()?.model(owner, name))
}
