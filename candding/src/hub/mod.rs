//! Locating model files on disk.

pub mod cache;
#[cfg(feature = "hf-cli")]
pub mod cli;

use std::path::Path;
use std::path::PathBuf;

use crate::error::CanddingError;
use crate::error::Result;
use crate::registry::WeightsFormat;

/// Files a safetensors model needs; onnx, bin, gguf and openvino exports are skipped.
pub const INCLUDE_PATTERNS: &[&str] = &["*.json", "*.safetensors", "1_Pooling/*", "*_Dense/*"];

/// The same list plus the root torch pickle, for a repository that publishes no safetensors.
const PICKLE_INCLUDE_PATTERNS: &[&str] = &[
  "*.json",
  "*.safetensors",
  "1_Pooling/*",
  "*_Dense/*",
  "pytorch_model.bin",
];

pub fn include_patterns(format: WeightsFormat) -> &'static [&'static str] {
  match format {
    WeightsFormat::Safetensors => INCLUDE_PATTERNS,
    WeightsFormat::Pickle => PICKLE_INCLUDE_PATTERNS,
  }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelSource {
  Hub { repo_id: String, revision: String },
  Local(PathBuf),
}

impl ModelSource {
  /// An existing directory is a local model; anything else is a hub id.
  pub fn parse(spec: &str, revision: &str) -> Self {
    let path = Path::new(spec);
    if path.is_dir() {
      ModelSource::Local(path.to_path_buf())
    } else {
      ModelSource::Hub {
        repo_id: spec.to_string(),
        revision: revision.to_string(),
      }
    }
  }
}

/// The `hf download` invocation that would populate the cache for a model.
pub fn download_hint(repo_id: &str, revision: &str, format: WeightsFormat) -> String {
  let mut hint = format!("hf download {repo_id}");
  for pattern in include_patterns(format) {
    hint.push_str(&format!(" --include \"{pattern}\""));
  }
  if revision != "main" {
    hint.push_str(&format!(" --revision {revision}"));
  }
  hint
}

pub fn resolve(source: &ModelSource, format: WeightsFormat) -> Result<PathBuf> {
  match source {
    ModelSource::Local(dir) => dir
      .is_dir()
      .then(|| dir.clone())
      .ok_or_else(|| CanddingError::MissingDir(dir.clone())),
    ModelSource::Hub { repo_id, revision } => {
      resolve_hub(&cache::cache_dir(), repo_id, revision, format)
    }
  }
}

fn resolve_hub(
  cache_root: &Path,
  repo_id: &str,
  revision: &str,
  format: WeightsFormat,
) -> Result<PathBuf> {
  if let Some(dir) = cache::snapshot_dir(cache_root, repo_id, revision) {
    return Ok(dir);
  }
  fetch_missing(repo_id, revision, format)
}

#[cfg(feature = "hf-cli")]
fn fetch_missing(repo_id: &str, revision: &str, format: WeightsFormat) -> Result<PathBuf> {
  let revision = (revision != "main").then_some(revision);
  cli::download(repo_id, revision, format)
}

#[cfg(not(feature = "hf-cli"))]
fn fetch_missing(repo_id: &str, revision: &str, format: WeightsFormat) -> Result<PathBuf> {
  Err(CanddingError::ModelNotFound {
    id: repo_id.to_string(),
    hint: download_hint(repo_id, revision, format),
  })
}

#[cfg(test)]
mod tests {
  use tempfile::tempdir;

  use super::*;

  #[test]
  fn parse_prefers_existing_directory() {
    let dir = tempdir().unwrap();
    let spec = dir.path().to_str().unwrap();
    assert_eq!(
      ModelSource::parse(spec, "main"),
      ModelSource::Local(dir.path().to_path_buf())
    );
    assert_eq!(
      ModelSource::parse("BAAI/bge-small-en-v1.5", "v2"),
      ModelSource::Hub {
        repo_id: "BAAI/bge-small-en-v1.5".into(),
        revision: "v2".into()
      }
    );
  }

  #[test]
  fn hint_lists_patterns_and_revision() {
    let hint = download_hint("org/model", "abc", WeightsFormat::Safetensors);
    assert!(hint.starts_with("hf download org/model --include \"*.json\""));
    assert!(hint.ends_with("--revision abc"));
    assert!(!download_hint("org/model", "main", WeightsFormat::Safetensors).contains("--revision"));
  }

  /// The pickle list is the safetensors list plus one root pattern. huggingface_hub matches a pattern against the
  /// whole relative path, so `pytorch_model.bin` takes the root file and leaves `onnx/model.onnx_data` and the e5
  /// repositories' `openvino/openvino_model.bin` behind.
  #[test]
  fn the_pickle_patterns_add_only_the_root_bin() {
    let safetensors = include_patterns(WeightsFormat::Safetensors);
    let pickle = include_patterns(WeightsFormat::Pickle);
    assert_eq!(safetensors, INCLUDE_PATTERNS);
    assert_eq!(&pickle[..safetensors.len()], safetensors);
    assert_eq!(pickle[safetensors.len()..], ["pytorch_model.bin"]);
    assert!(
      download_hint("org/m", "main", WeightsFormat::Pickle)
        .contains("--include \"pytorch_model.bin\"")
    );
    assert!(
      !download_hint("org/m", "main", WeightsFormat::Safetensors).contains("pytorch_model.bin")
    );
  }

  #[test]
  fn missing_local_dir_errors() {
    let err = resolve(
      &ModelSource::Local(PathBuf::from("/definitely/missing")),
      WeightsFormat::Safetensors,
    )
    .unwrap_err();
    assert!(matches!(err, CanddingError::MissingDir(_)));
  }

  #[cfg(not(feature = "hf-cli"))]
  #[test]
  fn missing_hub_model_reports_hint() {
    let cache = tempdir().unwrap();
    let err = resolve_hub(
      cache.path(),
      "org/missing",
      "main",
      WeightsFormat::Safetensors,
    )
    .unwrap_err();
    match err {
      CanddingError::ModelNotFound { id, hint } => {
        assert_eq!(id, "org/missing");
        assert!(hint.contains("hf download org/missing"));
      }
      other => panic!("unexpected {other:?}"),
    }
  }
}
