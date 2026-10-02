//! Hugging Face hub cache layout.

use std::env;
use std::ffi::OsString;
use std::fs;
use std::path::Path;
use std::path::PathBuf;

/// Where the cache is and whether the hub may be reached; `endpoint` and `token` are `None` outside tests, which
/// leaves both to hf-hub and its reading of `HF_ENDPOINT`, `HF_TOKEN` and the token file.
#[derive(Clone)]
pub struct HubConfig {
  pub cache: PathBuf,
  pub offline: bool,
  pub endpoint: Option<String>,
  pub token: Option<String>,
}

impl HubConfig {
  /// The cache `cache_dir` finds, and `HF_HUB_OFFLINE`.
  pub fn from_env() -> Self {
    Self {
      cache: cache_dir(),
      offline: offline(env::var("HF_HUB_OFFLINE").ok().as_deref()),
      endpoint: None,
      token: None,
    }
  }
}

/// huggingface_hub's reading of `HF_HUB_OFFLINE`: `1`, `ON`, `YES` or `TRUE`, in any case.
pub fn offline(value: Option<&str>) -> bool {
  value
    .is_some_and(|value| ["1", "ON", "YES", "TRUE"].contains(&value.to_ascii_uppercase().as_str()))
}

/// huggingface_hub's order: `$HF_HUB_CACHE`, else `$HF_HOME/hub`, else `$XDG_CACHE_HOME/huggingface/hub`, else
/// `~/.cache/huggingface/hub`.
pub fn cache_dir() -> PathBuf {
  cache_dir_from(
    env::var_os("HF_HUB_CACHE"),
    env::var_os("HF_HOME"),
    env::var_os("XDG_CACHE_HOME"),
    dirs::home_dir(),
  )
}

pub fn cache_dir_from(
  hub_cache: Option<OsString>,
  hf_home: Option<OsString>,
  xdg_cache_home: Option<OsString>,
  home: Option<PathBuf>,
) -> PathBuf {
  if let Some(dir) = hub_cache {
    return PathBuf::from(dir);
  }
  if let Some(home) = hf_home {
    return PathBuf::from(home).join("hub");
  }
  let cache = match xdg_cache_home {
    Some(dir) => PathBuf::from(dir),
    None => home.unwrap_or_else(|| PathBuf::from(".")).join(".cache"),
  };
  cache.join("huggingface").join("hub")
}

/// `BAAI/bge-small-en-v1.5` becomes `models--BAAI--bge-small-en-v1.5`.
pub fn repo_dir_name(repo_id: &str) -> String {
  format!("models--{}", repo_id.replace('/', "--"))
}

/// Where candding marks `commit` while a fetch writes its snapshot: outside `snapshots/`, in its own directory of the
/// cache root.
pub fn in_progress_marker(cache: &Path, repo_id: &str, commit: &str) -> PathBuf {
  cache
    .join(".candding")
    .join("in-progress")
    .join(repo_dir_name(repo_id))
    .join(commit)
}

/// The snapshot directory for a revision, a branch or tag through its ref and a bare commit as it is, unless a fetch
/// of candding's left it marked in progress.
pub fn snapshot_dir(cache: &Path, repo_id: &str, revision: &str) -> Option<PathBuf> {
  let repo = cache.join(repo_dir_name(repo_id));
  let hash = match fs::read_to_string(repo.join("refs").join(revision)) {
    Ok(hash) => hash.trim().to_string(),
    Err(_) => revision.to_string(),
  };
  let snapshot = repo.join("snapshots").join(&hash);
  let complete = !in_progress_marker(cache, repo_id, &hash).exists();
  (complete && snapshot.is_dir()).then_some(snapshot)
}

#[cfg(test)]
mod tests {
  use std::ffi::OsString;

  use tempfile::tempdir;

  use super::*;

  #[test]
  fn offline_reads_huggingface_hub_s_true_values() {
    for value in ["1", "on", "Yes", "TRUE"] {
      assert!(offline(Some(value)), "{value}");
    }
    for value in [None, Some(""), Some("0"), Some("false"), Some("2")] {
      assert!(!offline(value), "{value:?}");
    }
  }

  #[test]
  fn hub_cache_env_wins() {
    let dir = cache_dir_from(
      Some(OsString::from("/x/hub")),
      Some(OsString::from("/y")),
      Some(OsString::from("/xdg")),
      Some(PathBuf::from("/home/u")),
    );
    assert_eq!(dir, PathBuf::from("/x/hub"));
  }

  #[test]
  fn hf_home_adds_hub_and_wins_over_xdg_cache_home() {
    let dir = cache_dir_from(
      None,
      Some(OsString::from("/y")),
      Some(OsString::from("/xdg")),
      Some(PathBuf::from("/home/u")),
    );
    assert_eq!(dir, PathBuf::from("/y/hub"));
  }

  #[test]
  fn xdg_cache_home_wins_over_home() {
    let xdg = Some(OsString::from("/xdg"));
    let dir = cache_dir_from(None, None, xdg, Some(PathBuf::from("/home/u")));
    assert_eq!(dir, PathBuf::from("/xdg/huggingface/hub"));
  }

  #[test]
  fn default_is_under_home() {
    let dir = cache_dir_from(None, None, None, Some(PathBuf::from("/home/u")));
    assert_eq!(dir, PathBuf::from("/home/u/.cache/huggingface/hub"));
  }

  #[test]
  fn repo_dir_name_replaces_slash() {
    assert_eq!(
      repo_dir_name("BAAI/bge-small-en-v1.5"),
      "models--BAAI--bge-small-en-v1.5"
    );
  }

  fn fake_repo(cache: &Path, repo_id: &str, hash: &str) -> PathBuf {
    let repo = cache.join(repo_dir_name(repo_id));
    fs::create_dir_all(repo.join("refs")).unwrap();
    fs::write(repo.join("refs").join("main"), format!("{hash}\n")).unwrap();
    let snapshot = repo.join("snapshots").join(hash);
    fs::create_dir_all(&snapshot).unwrap();
    snapshot
  }

  #[test]
  fn resolves_main_through_refs() {
    let cache = tempdir().unwrap();
    let snapshot = fake_repo(cache.path(), "org/model", "abc123");
    assert_eq!(
      snapshot_dir(cache.path(), "org/model", "main"),
      Some(snapshot)
    );
  }

  #[test]
  fn a_bare_hash_resolves_with_no_ref_as_another_tool_leaves_it() {
    let cache = tempdir().unwrap();
    let repo = cache.path().join(repo_dir_name("org/model"));
    let snapshot = repo.join("snapshots").join("abc123");
    fs::create_dir_all(&snapshot).unwrap();
    assert_eq!(
      snapshot_dir(cache.path(), "org/model", "abc123"),
      Some(snapshot)
    );
  }

  #[test]
  fn a_snapshot_marked_in_progress_does_not_resolve_by_commit_or_by_branch() {
    let cache = tempdir().unwrap();
    let snapshot = fake_repo(cache.path(), "org/model", "abc123");
    let marker = in_progress_marker(cache.path(), "org/model", "abc123");
    assert!(marker.starts_with(cache.path().join(".candding")));
    fs::create_dir_all(marker.parent().unwrap()).unwrap();
    fs::write(&marker, "").unwrap();
    assert_eq!(snapshot_dir(cache.path(), "org/model", "abc123"), None);
    assert_eq!(snapshot_dir(cache.path(), "org/model", "main"), None);
    fs::remove_file(&marker).unwrap();
    let found = snapshot_dir(cache.path(), "org/model", "abc123");
    assert_eq!(found, Some(snapshot));
  }

  #[test]
  fn missing_repo_is_none() {
    let cache = tempdir().unwrap();
    assert_eq!(snapshot_dir(cache.path(), "org/missing", "main"), None);
  }
}
