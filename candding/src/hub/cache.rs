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

/// Where candding records a completed fetch of `commit`: outside `snapshots/`, in its own directory of the cache root.
pub fn completion_marker(cache: &Path, repo_id: &str, commit: &str) -> PathBuf {
  cache
    .join(".candding")
    .join("complete")
    .join(repo_dir_name(repo_id))
    .join(commit)
}

/// The snapshot directory for a revision, if the cache holds it complete: a branch or tag through its ref, a bare
/// commit only with candding's completion marker or a ref that names it.
pub fn snapshot_dir(cache: &Path, repo_id: &str, revision: &str) -> Option<PathBuf> {
  let repo = cache.join(repo_dir_name(repo_id));
  let (hash, complete) = match fs::read_to_string(repo.join("refs").join(revision)) {
    Ok(hash) => (hash.trim().to_string(), true),
    Err(_) => (
      revision.to_string(),
      completion_marker(cache, repo_id, revision).is_file() || names(&repo.join("refs"), revision),
    ),
  };
  let snapshot = repo.join("snapshots").join(hash);
  (complete && snapshot.is_dir()).then_some(snapshot)
}

/// Whether a ref file at any depth under `refs` holds `commit`, as huggingface_hub writes one for a branch it fetched.
fn names(refs: &Path, commit: &str) -> bool {
  fs::read_dir(refs)
    .into_iter()
    .flatten()
    .flatten()
    .any(|entry| {
      let path = entry.path();
      match path.is_dir() {
        true => names(&path, commit),
        false => fs::read_to_string(&path).is_ok_and(|text| text.trim() == commit),
      }
    })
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
  fn resolves_bare_hash() {
    let cache = tempdir().unwrap();
    let snapshot = fake_repo(cache.path(), "org/model", "abc123");
    assert_eq!(
      snapshot_dir(cache.path(), "org/model", "abc123"),
      Some(snapshot)
    );
  }

  #[test]
  fn a_bare_hash_counts_only_with_the_completion_marker_or_a_ref_naming_it() {
    let cache = tempdir().unwrap();
    let repo = cache.path().join(repo_dir_name("org/model"));
    let snapshot = repo.join("snapshots").join("abc123");
    fs::create_dir_all(&snapshot).unwrap();
    assert_eq!(snapshot_dir(cache.path(), "org/model", "abc123"), None);
    let marker = completion_marker(cache.path(), "org/model", "abc123");
    assert!(marker.starts_with(cache.path().join(".candding")));
    fs::create_dir_all(marker.parent().unwrap()).unwrap();
    fs::write(&marker, "").unwrap();
    let found = snapshot_dir(cache.path(), "org/model", "abc123");
    assert_eq!(found.as_ref(), Some(&snapshot));
    fs::remove_file(&marker).unwrap();
    fs::create_dir_all(repo.join("refs/pr")).unwrap();
    fs::write(repo.join("refs/pr/1"), "abc123\n").unwrap();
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
