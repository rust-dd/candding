//! A snapshot counts as complete only once every file has arrived, so what marks it complete is written last.

use tempfile::tempdir;

use super::ID;
use super::REPO;
use super::SHA;
use super::config;
use super::hub;
use super::server::Reply;
use super::server::Server;
use crate::hub::download::fetch;
use crate::hub::resolve_hub;
use crate::registry::WeightsFormat;

/// `hub`, except that the HEAD of `config.json`, the second file, is refused.
fn refusing_the_second_file(method: &str, path: &str) -> Reply {
  match method == "HEAD" && path.ends_with(&format!("/resolve/{SHA}/config.json")) {
    true => Reply::new(403, ""),
    false => hub(method, path),
  }
}

/// Written before the downloads, the way huggingface_hub writes it, the ref would make this snapshot resolve.
#[test]
fn an_interrupted_branch_download_writes_no_ref_and_resolves_again() {
  let server = Server::start(refusing_the_second_file);
  let cache = tempdir().unwrap();
  let config = config(cache.path(), &server.url);
  assert!(fetch(&config, ID, "main", WeightsFormat::Safetensors).is_err());
  let repo = cache.path().join(REPO);
  let first = repo
    .join("snapshots")
    .join(SHA)
    .join("1_Pooling/config.json");
  assert!(first.is_file(), "the first file arrived");
  assert!(!repo.join("refs/main").exists());
  let before = server.requests().len();
  assert!(resolve_hub(&config, ID, "main", WeightsFormat::Safetensors).is_err());
  assert!(server.requests().len() > before, "taken as complete");
}
