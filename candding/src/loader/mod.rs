//! Discovery of the files inside a model snapshot.

use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::path::PathBuf;

use serde::Deserialize;

use crate::error::CanddingError;
use crate::error::Result;
use crate::pooling::Pooling;

#[derive(Clone, Debug)]
pub struct ModelFiles {
  pub dir: PathBuf,
  pub config: PathBuf,
  pub tokenizer: PathBuf,
  pub tokenizer_config: Option<PathBuf>,
  pub weights: Vec<PathBuf>,
  pub pooling_config: Option<PathBuf>,
  pub sentence_bert_config: Option<PathBuf>,
  pub modules: Option<PathBuf>,
  pub dense_dirs: Vec<PathBuf>,
  /// `sparse_linear.pt`, `BAAI/bge-m3`'s sparse head weights — a file separate from `weights`, present only when
  /// the snapshot was fetched with it. `None` on a snapshot that predates the hub's own include patterns reaching
  /// this file, or on any checkpoint that does not run `SparseHead::M3Linear`.
  pub sparse_linear: Option<PathBuf>,
}

pub fn discover(dir: &Path) -> Result<ModelFiles> {
  if !dir.is_dir() {
    return Err(CanddingError::MissingDir(dir.to_path_buf()));
  }
  let modules = optional(dir, "modules.json");
  let dense_dirs = match &modules {
    Some(path) => dense_dirs(dir, &read_modules(path)?)?,
    None => Vec::new(),
  };
  Ok(ModelFiles {
    dir: dir.to_path_buf(),
    config: required(dir, "config.json")?,
    tokenizer: required(dir, "tokenizer.json")?,
    tokenizer_config: optional(dir, "tokenizer_config.json"),
    weights: weight_files(dir)?,
    pooling_config: optional(dir, "1_Pooling/config.json"),
    sentence_bert_config: optional(dir, "sentence_bert_config.json"),
    modules,
    dense_dirs,
    sparse_linear: optional(dir, "sparse_linear.pt"),
  })
}

/// The `modules.json` types candding runs: three it needs no files for and the `Dense` it loads here.
const MODULE_TYPES: [&str; 4] = ["Transformer", "Pooling", "Normalize", "Dense"];

/// `{n}_Dense` directories named by `modules.json`, in pipeline order; each needs its config and weights.
///
/// A type candding does not run is named in an error rather than skipped. `modules.json` is the pipeline the
/// repository publishes, and sentence-transformers also has `LSTM`, `CNN`, `WeightedLayerPooling` and `Asym`
/// modules: one of those between the transformer and the pooling head changes the vectors, and dropping it
/// silently would answer with numbers the repository does not describe.
fn dense_dirs(dir: &Path, modules: &[Module]) -> Result<Vec<PathBuf>> {
  for module in modules {
    let kind = module.kind.rsplit('.').next().unwrap_or_default();
    if !MODULE_TYPES.contains(&kind) {
      return Err(CanddingError::UnsupportedModule(module.kind.clone()));
    }
  }
  modules
    .iter()
    .filter(|m| m.kind.ends_with(".Dense"))
    .map(|m| {
      let path = dir.join(&m.path);
      required(&path, "config.json")?;
      required(&path, "model.safetensors")?;
      Ok(path)
    })
    .collect()
}

fn required(dir: &Path, name: &str) -> Result<PathBuf> {
  let path = dir.join(name);
  path
    .is_file()
    .then_some(path)
    .ok_or_else(|| CanddingError::MissingFile(dir.join(name)))
}

fn optional(dir: &Path, name: &str) -> Option<PathBuf> {
  let path = dir.join(name);
  path.is_file().then_some(path)
}

#[derive(Deserialize)]
struct WeightIndex {
  weight_map: HashMap<String, String>,
}

/// `model.safetensors`, else every shard named in `model.safetensors.index.json`, else `pytorch_model.bin` for a
/// repository that publishes only a torch pickle, as `BAAI/bge-m3` does.
fn weight_files(dir: &Path) -> Result<Vec<PathBuf>> {
  let single = dir.join("model.safetensors");
  if single.is_file() {
    return Ok(vec![single]);
  }
  let index = dir.join("model.safetensors.index.json");
  if index.is_file() {
    let parsed: WeightIndex = serde_json::from_str(&fs::read_to_string(&index)?)?;
    let shards: BTreeSet<String> = parsed.weight_map.into_values().collect();
    return Ok(shards.into_iter().map(|shard| dir.join(shard)).collect());
  }
  let pickle = dir.join("pytorch_model.bin");
  if pickle.is_file() {
    return Ok(vec![pickle]);
  }
  Err(CanddingError::MissingWeights(dir.to_path_buf()))
}

#[derive(Deserialize)]
struct RawConfig {
  model_type: String,
  #[serde(default)]
  position_embedding_type: Option<String>,
}

/// The architecture key a checkpoint dispatches on: its `config.json` `model_type`, except where two
/// architectures share one. `jinaai/jina-embeddings-v2-*` declares `"model_type": "bert"` in all six
/// repositories and is told apart by `"position_embedding_type": "alibi"`, the field
/// `JinaBertEmbeddings.__init__` reads to decide whether a position table is built at all. This is the single
/// resolution point: `Family::from_model_type` and `models::load_encoder` both branch on what it returns, and two
/// functions that disagree for one architecture is how a dispatch goes stale.
pub fn read_architecture(config: &Path) -> Result<String> {
  let raw: RawConfig = serde_json::from_str(&fs::read_to_string(config)?)?;
  if raw.model_type == "bert" && raw.position_embedding_type.as_deref() == Some("alibi") {
    return Ok("jina_bert".to_string());
  }
  Ok(raw.model_type)
}

/// The `1_Pooling/config.json` modes candding implements; sentence-transformers also has `max_tokens`,
/// `weightedmean_tokens` and `mean_sqrt_len_tokens`.
const POOLING_MODES: [&str; 3] = [
  "pooling_mode_cls_token",
  "pooling_mode_mean_tokens",
  "pooling_mode_lasttoken",
];

/// sentence-transformers `1_Pooling/config.json`; a config that asks for no mode at all is a mean, which is the
/// library's own default.
///
/// A mode candding does not implement is named in an error rather than pooled as a mean: the three it leaves out
/// each return a different vector, so the fallback would answer with numbers the repository does not describe
/// under the name of a model that is right.
pub fn read_pooling(path: &Path) -> Result<Pooling> {
  let raw: BTreeMap<String, serde_json::Value> = serde_json::from_str(&fs::read_to_string(path)?)?;
  let requested = |key: &str| raw.get(key).and_then(serde_json::Value::as_bool) == Some(true);
  let unknown = raw.iter().find(|(key, value)| {
    key.starts_with("pooling_mode_")
      && value.as_bool() == Some(true)
      && !POOLING_MODES.contains(&key.as_str())
  });
  if let Some((mode, _)) = unknown {
    return Err(CanddingError::UnsupportedPooling(mode.clone()));
  }
  Ok(if requested("pooling_mode_cls_token") {
    Pooling::Cls
  } else if requested("pooling_mode_lasttoken") {
    Pooling::LastToken
  } else {
    Pooling::Mean
  })
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct SentenceBertConfig {
  max_seq_length: Option<usize>,
}

/// The sequence length a sentence-transformers repository was trained for, from its `sentence_bert_config.json`.
/// It is the length the model card advertises and is often shorter than the position table: `all-MiniLM-L6-v2`
/// publishes 256 against a table of 512. A repository that omits the key, or writes a zero, has none to offer.
pub fn read_max_seq_length(path: &Path) -> Result<Option<usize>> {
  let cfg: SentenceBertConfig = serde_json::from_str(&fs::read_to_string(path)?)?;
  Ok(cfg.max_seq_length.filter(|&len| len > 0))
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
pub struct Module {
  #[serde(rename = "type")]
  pub kind: String,
  #[serde(default)]
  pub path: String,
}

/// Pipeline entries from `modules.json` in order.
pub fn read_modules(path: &Path) -> Result<Vec<Module>> {
  Ok(serde_json::from_str(&fs::read_to_string(path)?)?)
}

pub fn has_normalize(modules: &[Module]) -> bool {
  modules.iter().any(|m| m.kind.ends_with("Normalize"))
}

#[cfg(test)]
mod tests;
