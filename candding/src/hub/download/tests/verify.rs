//! A downloaded file has to match the listing: a non-success answer is an error and never a file, nothing of a failed
//! file stays behind for a later resolve, and a fetch repairs a snapshot that holds one.

use std::fs;
use std::path::Path;

use tempfile::tempdir;

use super::ID;
use super::REPO;
use super::SHA;
use super::body;
use super::config;
use super::hub;
use super::server::Reply;
use super::server::Server;
use crate::error::CanddingError;
use crate::hub::download::fetch;
use crate::hub::resolve_hub;
use crate::registry::WeightsFormat;

/// `hub`, except that every GET of `file` answers `status` with `error`.
fn failing_get(
  file: &'static str,
  status: u16,
  error: &'static str,
) -> impl Fn(&str, &str) -> Reply + Send + Sync + 'static {
  move |method, path| match method == "GET" && path.ends_with(&format!("/resolve/{SHA}/{file}")) {
    true => Reply::new(status, error),
    false => hub(method, path),
  }
}

/// The requests for `file` the hub saw, in order.
fn requests_for(server: &Server, file: &str) -> Vec<String> {
  let suffix = format!("/{ID}/resolve/{SHA}/{file}");
  server
    .requests()
    .into_iter()
    .filter(|request| request.ends_with(&suffix))
    .collect()
}

fn a_blob_holds(cache: &Path, bytes: &str) -> bool {
  let blobs = fs::read_dir(cache.join(REPO).join("blobs"));
  blobs
    .into_iter()
    .flatten()
    .flatten()
    .any(|entry| fs::read_to_string(entry.path()).is_ok_and(|text| text == bytes))
}

/// An LFS file is refused by its size; a file git stores, by its blob id even when the size agrees.
#[test]
fn a_non_success_get_is_an_error_and_never_a_file() {
  for (file, status, error) in [
    ("model.safetensors", 403, "Forbidden"),
    ("config.json", 404, "Entry not found here"),
  ] {
    let server = Server::start(failing_get(file, status, error));
    let cache = tempdir().unwrap();
    let config = config(cache.path(), &server.url);
    match fetch(&config, ID, "main", WeightsFormat::Safetensors) {
      Err(CanddingError::DownloadFailed { id, reason }) => {
        assert_eq!(id, ID);
        assert!(reason.contains(&format!("`{file}`")), "{reason}");
      }
      other => panic!("{file}: {other:?}"),
    }
    let pointer = cache
      .path()
      .join(REPO)
      .join("snapshots")
      .join(SHA)
      .join(file);
    assert!(fs::symlink_metadata(pointer).is_err(), "{file} stayed");
    assert!(
      !a_blob_holds(cache.path(), error),
      "{file}'s error body stayed"
    );
    assert!(!cache.path().join(REPO).join("refs/main").exists());
    let gets = requests_for(&server, file);
    assert_eq!(
      gets.iter().filter(|r| r.starts_with("GET")).count(),
      2,
      "{gets:?}"
    );
    let before = server.requests().len();
    assert!(resolve_hub(&config, ID, "main", WeightsFormat::Safetensors).is_err());
    assert!(
      server.requests().len() > before,
      "{file}: taken as complete"
    );
  }
}

/// A blob the cache already holds under the hub's ETag is linked first; when it does not match, it is downloaded again.
#[test]
fn a_stale_blob_in_the_cache_is_downloaded_again() {
  let server = Server::start(hub);
  let cache = tempdir().unwrap();
  let blobs = cache.path().join(REPO).join("blobs");
  fs::create_dir_all(&blobs).unwrap();
  fs::write(blobs.join("blob-model.safetensors"), "stale").unwrap();
  let config = config(cache.path(), &server.url);
  let snapshot = fetch(&config, ID, "main", WeightsFormat::Safetensors).unwrap();
  let model = "model.safetensors";
  assert_eq!(
    fs::read_to_string(snapshot.join(model)).unwrap(),
    body(model)
  );
  let methods: Vec<String> = requests_for(&server, model)
    .iter()
    .map(|request| request.split(' ').next().unwrap().to_string())
    .collect();
  assert_eq!(methods, ["HEAD", "HEAD", "GET"]);
}

/// The state a fetch before this check could leave: every file linked, the ref written, one blob an error body.
#[cfg(unix)]
#[test]
fn a_fetch_repairs_a_snapshot_whose_file_holds_an_error_body() {
  let server = Server::start(hub);
  let cache = tempdir().unwrap();
  let repo = cache.path().join(REPO);
  let snapshot = repo.join("snapshots").join(SHA);
  for file in ["1_Pooling/config.json", "config.json", "model.safetensors"] {
    let blob = repo
      .join("blobs")
      .join(format!("blob-{}", file.replace('/', "-")));
    let pointer = snapshot.join(file);
    fs::create_dir_all(blob.parent().unwrap()).unwrap();
    fs::create_dir_all(pointer.parent().unwrap()).unwrap();
    let damaged = file == "model.safetensors";
    fs::write(
      &blob,
      if damaged {
        "interrupted".into()
      } else {
        body(file)
      },
    )
    .unwrap();
    std::os::unix::fs::symlink(&blob, &pointer).unwrap();
  }
  fs::create_dir_all(repo.join("refs")).unwrap();
  fs::write(repo.join("refs/main"), SHA).unwrap();
  let config = config(cache.path(), &server.url);
  fetch(&config, ID, "main", WeightsFormat::Safetensors).unwrap();
  let model = "model.safetensors";
  assert_eq!(
    fs::read_to_string(snapshot.join(model)).unwrap(),
    body(model)
  );
  assert!(!a_blob_holds(cache.path(), "interrupted"));
  let file_requests = |server: &Server| -> usize {
    server
      .requests()
      .iter()
      .filter(|r| r.contains("/resolve/"))
      .count()
  };
  assert_eq!(
    requests_for(&server, model),
    [
      format!("HEAD /{ID}/resolve/{SHA}/{model}"),
      format!("GET /{ID}/resolve/{SHA}/{model}")
    ]
  );
  assert_eq!(file_requests(&server), 2);
  fetch(&config, ID, "main", WeightsFormat::Safetensors).unwrap();
  assert_eq!(
    file_requests(&server),
    2,
    "a second fetch found every file intact"
  );
}

/// A copied pointer, as hf-hub writes on Windows, does not name its blob, so only the download past the cache fixes it.
#[test]
fn a_fetch_repairs_a_copied_file_whose_blob_it_cannot_find() {
  let server = Server::start(hub);
  let cache = tempdir().unwrap();
  let repo = cache.path().join(REPO);
  let snapshot = repo.join("snapshots").join(SHA);
  fs::create_dir_all(repo.join("blobs")).unwrap();
  fs::create_dir_all(snapshot.join("1_Pooling")).unwrap();
  for file in ["1_Pooling/config.json", "config.json"] {
    fs::write(snapshot.join(file), body(file)).unwrap();
  }
  fs::write(repo.join("blobs/blob-model.safetensors"), "interrupted").unwrap();
  fs::write(snapshot.join("model.safetensors"), "interrupted").unwrap();
  let config = config(cache.path(), &server.url);
  fetch(&config, ID, "main", WeightsFormat::Safetensors).unwrap();
  let model = "model.safetensors";
  assert_eq!(
    fs::read_to_string(snapshot.join(model)).unwrap(),
    body(model)
  );
  assert!(!a_blob_holds(cache.path(), "interrupted"));
}
