//! Native downloads through hf-hub: list a revision's files, keep those the include patterns select, and fetch
//! each one into the hugging face cache.

mod failure;
mod listing;
mod lock;
#[cfg(test)]
mod tests;
mod verify;

use std::fs;
use std::path::Path;
use std::path::PathBuf;

use failure::Step;
use hf_hub::HFClient;
use hf_hub::HFError;
use hf_hub::HFRepositorySync;
use hf_hub::HFResult;
use hf_hub::RepoTypeModel;
use hf_hub::split_id;
use listing::ListedFile;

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
  let _lock = lock::repository(&config.cache, repo_id)?;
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
  listing::check_commit(repo_id, &commit)?;
  let files = listing::files(
    repo
      .list_tree()
      .revision(commit.as_str())
      .recursive(true)
      .send()
      .map_err(failed(Step::Listing))?,
  );
  listing::check_paths(repo_id, &files)?;
  let paths: Vec<String> = files.iter().map(|file| file.path.clone()).collect();
  let selected = pattern::select(include_patterns(format), &paths);
  let wanted = files
    .iter()
    .filter(|file| selected.contains(&file.path.as_str()));
  tracing::info!(
    repo_id,
    revision,
    commit = commit.as_str(),
    files = selected.len(),
    "downloading"
  );
  let repo_dir = config.cache.join(cache::repo_dir_name(repo_id));
  for file in wanted {
    if !download(&repo, file, &commit, &repo_dir, failed(Step::File))? {
      return Err(CanddingError::DownloadFailed {
        id: repo_id.to_string(),
        reason: format!(
          "`{}` did not match the hub's listing twice, the second time downloaded past the cache; no copy was kept",
          file.path
        ),
      });
    }
  }
  let snapshot = repo_dir.join("snapshots").join(&commit);
  fs::create_dir_all(&snapshot)?;
  // The marker and the ref come last: a pinned resolve needs the one or a ref, a branch resolve its ref.
  let marker = cache::completion_marker(&config.cache, repo_id, &commit);
  if let Some(parent) = marker.parent() {
    fs::create_dir_all(parent)?;
  }
  fs::write(marker, "")?;
  if revision != commit {
    let reference = repo_dir.join("refs").join(revision);
    if let Some(parent) = reference.parent() {
      fs::create_dir_all(parent)?;
    }
    fs::write(reference, &commit)?;
  }
  Ok(snapshot)
}

/// Takes the snapshot's own copy of `file` or downloads it, then once more past the cache when the copy does not
/// match the listing; `false` when neither matches. hf-hub returns an existing pointer at a commit without a request.
fn download(
  repo: &HFRepositorySync<RepoTypeModel>,
  file: &ListedFile,
  commit: &str,
  repo_dir: &Path,
  failed: impl Fn(HFError) -> CanddingError,
) -> Result<bool> {
  let pointer = repo_dir.join("snapshots").join(commit).join(&file.path);
  for force in [false, true] {
    tracing::debug!(file = file.path, force, "fetching");
    repo
      .download_file()
      .filename(file.path.as_str())
      .revision(commit)
      .force_download(force)
      .send()
      .map_err(&failed)?;
    if verify::intact(&pointer, file)? {
      return Ok(true);
    }
    verify::discard(&pointer, repo_dir)?;
  }
  Ok(false)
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
