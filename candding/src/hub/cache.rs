//! Hugging Face hub cache layout.

use std::env;
use std::ffi::OsString;
use std::fs;
use std::path::Path;
use std::path::PathBuf;

/// `$HF_HUB_CACHE`, else `$HF_HOME/hub`, else `~/.cache/huggingface/hub`.
pub fn cache_dir() -> PathBuf {
  cache_dir_from(
    env::var_os("HF_HUB_CACHE"),
    env::var_os("HF_HOME"),
    dirs::home_dir(),
  )
}

pub fn cache_dir_from(
  hub_cache: Option<OsString>,
  hf_home: Option<OsString>,
  home: Option<PathBuf>,
) -> PathBuf {
  if let Some(dir) = hub_cache {
    return PathBuf::from(dir);
  }
  if let Some(home) = hf_home {
    return PathBuf::from(home).join("hub");
  }
  home
    .unwrap_or_else(|| PathBuf::from("."))
    .join(".cache")
    .join("huggingface")
    .join("hub")
}

/// `BAAI/bge-small-en-v1.5` becomes `models--BAAI--bge-small-en-v1.5`.
pub fn repo_dir_name(repo_id: &str) -> String {
  format!("models--{}", repo_id.replace('/', "--"))
}

/// The snapshot directory for a revision, if the cache holds it.
///
/// `refs/<revision>` maps a branch or tag to a commit hash; a bare commit hash
/// is looked up directly under `snapshots/`.
pub fn snapshot_dir(cache: &Path, repo_id: &str, revision: &str) -> Option<PathBuf> {
  let repo = cache.join(repo_dir_name(repo_id));
  let hash = fs::read_to_string(repo.join("refs").join(revision))
    .map(|h| h.trim().to_string())
    .unwrap_or_else(|_| revision.to_string());
  let snapshot = repo.join("snapshots").join(hash);
  snapshot.is_dir().then_some(snapshot)
}

#[cfg(test)]
mod tests {
  use std::ffi::OsString;

  use tempfile::tempdir;

  use super::*;

  #[test]
  fn hub_cache_env_wins() {
    let dir = cache_dir_from(
      Some(OsString::from("/x/hub")),
      Some(OsString::from("/y")),
      Some(PathBuf::from("/home/u")),
    );
    assert_eq!(dir, PathBuf::from("/x/hub"));
  }

  #[test]
  fn hf_home_adds_hub() {
    let dir = cache_dir_from(
      None,
      Some(OsString::from("/y")),
      Some(PathBuf::from("/home/u")),
    );
    assert_eq!(dir, PathBuf::from("/y/hub"));
  }

  #[test]
  fn default_is_under_home() {
    let dir = cache_dir_from(None, None, Some(PathBuf::from("/home/u")));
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
  fn resolves_bare_hash() {
    let cache = tempdir().unwrap();
    let snapshot = fake_repo(cache.path(), "org/model", "abc123");
    assert_eq!(
      snapshot_dir(cache.path(), "org/model", "abc123"),
      Some(snapshot)
    );
  }

  #[test]
  fn missing_repo_is_none() {
    let cache = tempdir().unwrap();
    assert_eq!(snapshot_dir(cache.path(), "org/missing", "main"), None);
  }
}
