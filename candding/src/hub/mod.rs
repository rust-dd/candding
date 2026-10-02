//! Locating model files on disk, and with the `download` feature fetching them into the hugging face cache.

pub mod cache;
#[cfg(feature = "download")]
pub mod download;
pub mod pattern;

use std::path::Path;
use std::path::PathBuf;

pub use cache::HubConfig;

use crate::error::CanddingError;
use crate::error::Result;
use crate::registry::WeightsFormat;

/// Files a safetensors model needs; onnx, bin, gguf and openvino exports are skipped.
pub const INCLUDE_PATTERNS: &[&str] = &["*.json", "*.safetensors", "1_Pooling/*", "*_Dense/*"];

/// The same list plus three root-only torch pickles: `pytorch_model.bin`, for a repository that publishes no
/// safetensors, `sparse_linear.pt`, `BAAI/bge-m3`'s sparse head, and `colbert_linear.pt`, its multi-vector head
/// (no other catalog repository ships either). The reference library's own loader (`FlagEmbedding`'s `runner.py`)
/// builds both side heads behind one guard, `os.path.exists(sparse_model_path) and
/// os.path.exists(colbert_model_path)`, and silently substitutes a randomly initialized head for whichever half
/// is missing rather than erroring — a fetch that brought only one of the two files would leave a caller loading
/// either head unable to tell a real checkpoint from that fallback. huggingface_hub matches every pattern here
/// with `fnmatch` against the whole relative path, and `fnmatch`'s `*` crosses `/` — that is why `*.json` alone
/// reaches `1_SpladePooling/config.json` for `prithivida/Splade_PP_en_v1` with neither `1_Pooling/*` nor
/// `*_Dense/*` doing anything. So this list reads as directory-scoped; it is not.
const PICKLE_INCLUDE_PATTERNS: &[&str] = &[
  "*.json",
  "*.safetensors",
  "1_Pooling/*",
  "*_Dense/*",
  "pytorch_model.bin",
  "sparse_linear.pt",
  "colbert_linear.pt",
];

/// The same base list plus `*.npy`, `*.vocab` and `stopwords.txt`, for a repository whose head weights are a raw
/// NumPy array rather than safetensors or a torch pickle. `Qdrant/minicoil-v1` is the one repository this
/// applies to today, and it needs all three: the matrix (`minicoil.triplet.model.npy`), the private word
/// vocabulary and stem-alias table (`minicoil.triplet.model.vocab`), and its own stopword list
/// (`stopwords.txt`, a different 743-byte file from the 936-byte one `Qdrant/bm25` and
/// `Qdrant/all_miniLM_L6_v2_with_attentions` share). Nothing here matches that repository's ONNX export tree
/// (`onnx/*`, none of which end in `.npy`, `.vocab` or share the bare root name `stopwords.txt`), so a fetch
/// against it still skips the 458 MB this port never reads.
const NPY_INCLUDE_PATTERNS: &[&str] = &[
  "*.json",
  "*.safetensors",
  "1_Pooling/*",
  "*_Dense/*",
  "*.npy",
  "*.vocab",
  "stopwords.txt",
];

/// `WeightsFormat::NoWeights` answers with no patterns at all: there is nothing this port would fetch for that
/// format, so an empty list is the honest answer rather than a placeholder one. In practice this arm is never
/// reached through `candding-cli fetch`, which recognizes `NoWeights` before calling `hub::resolve` at all (see
/// its own module doc) and explains itself instead of downloading nothing that looks like something; it exists
/// here only so this match stays exhaustive against a format a caller could still hand to `hub::resolve` or
/// `download_hint` directly.
pub fn include_patterns(format: WeightsFormat) -> &'static [&'static str] {
  match format {
    WeightsFormat::Safetensors => INCLUDE_PATTERNS,
    WeightsFormat::Pickle => PICKLE_INCLUDE_PATTERNS,
    WeightsFormat::Npy => NPY_INCLUDE_PATTERNS,
    WeightsFormat::NoWeights => &[],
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
      resolve_hub(&HubConfig::from_env(), repo_id, revision, format)
    }
  }
}

/// Fetches what the cache lacks at `revision`, contacting the hub even when a snapshot is already there.
#[cfg(feature = "download")]
pub fn fetch(repo_id: &str, revision: &str, format: WeightsFormat) -> Result<PathBuf> {
  download::fetch(&HubConfig::from_env(), repo_id, revision, format)
}

fn resolve_hub(
  config: &HubConfig,
  repo_id: &str,
  revision: &str,
  format: WeightsFormat,
) -> Result<PathBuf> {
  if let Some(dir) = cache::snapshot_dir(&config.cache, repo_id, revision) {
    return Ok(dir);
  }
  fetch_missing(config, repo_id, revision, format)
}

#[cfg(feature = "download")]
fn fetch_missing(
  config: &HubConfig,
  repo_id: &str,
  revision: &str,
  format: WeightsFormat,
) -> Result<PathBuf> {
  download::fetch(config, repo_id, revision, format)
}

#[cfg(not(feature = "download"))]
fn fetch_missing(
  _config: &HubConfig,
  repo_id: &str,
  revision: &str,
  format: WeightsFormat,
) -> Result<PathBuf> {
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

  /// The pickle list is the safetensors list plus three root patterns. huggingface_hub matches a pattern against
  /// the whole relative path, so `pytorch_model.bin` takes the root file and leaves `onnx/model.onnx_data` and
  /// the e5 repositories' `openvino/openvino_model.bin` behind, and `sparse_linear.pt`/`colbert_linear.pt`
  /// (`BAAI/bge-m3`'s sparse and multi-vector heads) each reach only the root file of that name. None of the
  /// three root patterns appears in the safetensors list.
  #[test]
  fn the_pickle_patterns_add_the_root_bin_and_bge_m3s_two_side_heads() {
    let safetensors = include_patterns(WeightsFormat::Safetensors);
    let pickle = include_patterns(WeightsFormat::Pickle);
    assert_eq!(safetensors, INCLUDE_PATTERNS);
    assert_eq!(&pickle[..safetensors.len()], safetensors);
    assert_eq!(
      pickle[safetensors.len()..],
      ["pytorch_model.bin", "sparse_linear.pt", "colbert_linear.pt"]
    );
    assert!(pickle.contains(&"sparse_linear.pt"));
    assert!(pickle.contains(&"colbert_linear.pt"));
    assert!(!safetensors.contains(&"sparse_linear.pt"));
    assert!(!safetensors.contains(&"colbert_linear.pt"));
    assert!(
      download_hint("org/m", "main", WeightsFormat::Pickle)
        .contains("--include \"pytorch_model.bin\"")
    );
    assert!(
      download_hint("org/m", "main", WeightsFormat::Pickle)
        .contains("--include \"sparse_linear.pt\"")
    );
    assert!(
      download_hint("org/m", "main", WeightsFormat::Pickle)
        .contains("--include \"colbert_linear.pt\"")
    );
    assert!(
      !download_hint("org/m", "main", WeightsFormat::Safetensors).contains("pytorch_model.bin")
    );
    assert!(
      !download_hint("org/m", "main", WeightsFormat::Safetensors).contains("sparse_linear.pt")
    );
    assert!(
      !download_hint("org/m", "main", WeightsFormat::Safetensors).contains("colbert_linear.pt")
    );
  }

  /// The npy list is the safetensors list plus three root patterns — `*.npy`, `*.vocab`, `stopwords.txt` — no
  /// `pytorch_model.bin` or `sparse_linear.pt`, which are torch pickle patterns this format has no use for.
  #[test]
  fn the_npy_patterns_add_the_npy_vocab_and_stopwords_patterns() {
    let safetensors = include_patterns(WeightsFormat::Safetensors);
    let npy = include_patterns(WeightsFormat::Npy);
    assert_eq!(&npy[..safetensors.len()], safetensors);
    assert_eq!(
      npy[safetensors.len()..],
      ["*.npy", "*.vocab", "stopwords.txt"]
    );
    assert!(!safetensors.contains(&"*.npy"));
    assert!(download_hint("org/m", "main", WeightsFormat::Npy).contains("--include \"*.npy\""));
    assert!(download_hint("org/m", "main", WeightsFormat::Npy).contains("--include \"*.vocab\""));
    assert!(
      download_hint("org/m", "main", WeightsFormat::Npy).contains("--include \"stopwords.txt\"")
    );
    assert!(!download_hint("org/m", "main", WeightsFormat::Npy).contains("pytorch_model.bin"));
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

  #[cfg(not(feature = "download"))]
  #[test]
  fn missing_hub_model_reports_hint() {
    let cache = tempdir().unwrap();
    let config = HubConfig {
      cache: cache.path().to_path_buf(),
      offline: false,
      endpoint: None,
      token: None,
    };
    let err = resolve_hub(&config, "org/missing", "main", WeightsFormat::Safetensors).unwrap_err();
    match err {
      CanddingError::ModelNotFound { id, hint } => {
        assert_eq!(id, "org/missing");
        assert!(hint.contains("hf download org/missing"));
      }
      other => panic!("unexpected {other:?}"),
    }
  }
}
