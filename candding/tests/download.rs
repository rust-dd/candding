//! Live downloads from huggingface.co, behind `model-tests`. Each runs in a child process whose `HF_HOME` is an
//! empty temporary directory and whose environment holds no token, so no stored token is ever read.

use std::env;
use std::fs;
use std::path::Path;
use std::process::Command;

use candding::CanddingError;
use candding::hub;
use candding::hub::ModelSource;
use candding::hub::cache;
use candding::registry::weights_format;
use sha2::Digest;
use sha2::Sha256;
use tempfile::tempdir;

const CHILD: &str = "CANDDING_DOWNLOAD_CHILD";
const MINILM: &str = "sentence-transformers/all-MiniLM-L6-v2";
const GEMMA: &str = "google/embeddinggemma-300m";

/// Runs the ignored test `name` in a child process and fails if anything besides the test harness printed.
fn run_child(name: &str, home: &Path) {
  let output = Command::new(env::current_exe().unwrap())
    .args([name, "--exact", "--ignored", "--test-threads=1"])
    .env(CHILD, "1")
    .env("HF_HOME", home)
    .env("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    .env_remove("HF_TOKEN")
    .env_remove("HF_TOKEN_PATH")
    .env_remove("HF_HUB_CACHE")
    .env_remove("HF_HUB_OFFLINE")
    .output()
    .unwrap();
  let stdout = String::from_utf8_lossy(&output.stdout);
  let stderr = String::from_utf8_lossy(&output.stderr);
  assert!(output.status.success(), "{stdout}\n{stderr}");
  assert!(stdout.contains("1 passed"), "{stdout}");
  let printed: Vec<&str> = stdout
    .lines()
    .filter(|line| !line.is_empty() && !line.starts_with("running ") && !line.starts_with("test "))
    .collect();
  assert!(
    printed.is_empty() && stderr.trim().is_empty(),
    "printed {printed:?}, {stderr}"
  );
}

fn files_under(dir: &Path, prefix: &str) -> Vec<String> {
  let mut files = Vec::new();
  for entry in fs::read_dir(dir).unwrap() {
    let path = entry.unwrap().path();
    let name = format!("{prefix}{}", path.file_name().unwrap().to_str().unwrap());
    if path.is_dir() {
      files.extend(files_under(&path, &format!("{name}/")));
    } else {
      files.push(name);
    }
  }
  files.sort();
  files
}

/// What huggingface_hub selected for `id` with its own include list when the fixture was written.
fn oracle(id: &str) -> Vec<String> {
  let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hub_patterns.json");
  let fixture: serde_json::Value =
    serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap();
  let list = serde_json::to_value(weights_format(id)).unwrap();
  let row = fixture["repositories"]
    .as_array()
    .unwrap()
    .iter()
    .find(|row| row["id"] == id);
  let selected = &row.expect("a fixture row")["selected"][list.as_str().unwrap()];
  let mut files: Vec<String> = serde_json::from_value(selected.clone()).unwrap();
  files.sort();
  files
}

fn sha256(path: &Path) -> String {
  let digest = Sha256::digest(fs::read(path).unwrap());
  digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[test]
#[cfg_attr(not(feature = "model-tests"), ignore)]
fn all_minilm_downloads_the_oracle_s_files_with_the_cached_bytes() {
  let home = tempdir().unwrap();
  run_child("child_downloads_all_minilm", home.path());
  let snapshot = cache::snapshot_dir(&home.path().join("hub"), MINILM, "main").expect("a snapshot");
  let files = files_under(&snapshot, "");
  assert_eq!(files, oracle(MINILM));
  let reference = cache::snapshot_dir(&cache::cache_dir(), MINILM, "main")
    .unwrap_or_else(|| panic!("the existing cache holds no {MINILM} to compare the bytes with"));
  for file in &files {
    let (downloaded, cached) = (sha256(&snapshot.join(file)), sha256(&reference.join(file)));
    assert_eq!(downloaded, cached, "{file}");
  }
}

#[test]
#[ignore = "run in a child process by all_minilm_downloads_the_oracle_s_files_with_the_cached_bytes"]
fn child_downloads_all_minilm() {
  if env::var_os(CHILD).is_some() {
    hub::resolve(&ModelSource::parse(MINILM, "main"), weights_format(MINILM)).unwrap();
  }
}

#[test]
#[cfg_attr(not(feature = "model-tests"), ignore)]
fn embeddinggemma_without_a_token_is_the_gated_error() {
  let home = tempdir().unwrap();
  run_child("child_expects_gated_embeddinggemma", home.path());
}

#[test]
#[ignore = "run in a child process by embeddinggemma_without_a_token_is_the_gated_error"]
fn child_expects_gated_embeddinggemma() {
  if env::var_os(CHILD).is_some() {
    match hub::resolve(&ModelSource::parse(GEMMA, "main"), weights_format(GEMMA)) {
      Err(CanddingError::GatedModel { id }) => assert_eq!(id, GEMMA),
      other => panic!("expected GatedModel, got {other:?}"),
    }
  }
}
