//! Discovery of the files inside a model snapshot.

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
  pub modules: Option<PathBuf>,
  pub dense_dirs: Vec<PathBuf>,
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
    modules,
    dense_dirs,
  })
}

/// `{n}_Dense` directories named by `modules.json`, in pipeline order; each needs its config and weights.
fn dense_dirs(dir: &Path, modules: &[Module]) -> Result<Vec<PathBuf>> {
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

/// `model.safetensors`, else every shard named in `model.safetensors.index.json`.
fn weight_files(dir: &Path) -> Result<Vec<PathBuf>> {
  let single = dir.join("model.safetensors");
  if single.is_file() {
    return Ok(vec![single]);
  }
  let index = dir.join("model.safetensors.index.json");
  if !index.is_file() {
    return Err(CanddingError::MissingFile(single));
  }
  let parsed: WeightIndex = serde_json::from_str(&fs::read_to_string(&index)?)?;
  let shards: BTreeSet<String> = parsed.weight_map.into_values().collect();
  Ok(shards.into_iter().map(|shard| dir.join(shard)).collect())
}

#[derive(Deserialize)]
struct RawConfig {
  model_type: String,
}

pub fn read_model_type(config: &Path) -> Result<String> {
  let raw: RawConfig = serde_json::from_str(&fs::read_to_string(config)?)?;
  Ok(raw.model_type)
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct PoolingConfig {
  pooling_mode_cls_token: bool,
  pooling_mode_mean_tokens: bool,
  pooling_mode_lasttoken: bool,
}

/// sentence-transformers `1_Pooling/config.json`; mean is the fallback.
pub fn read_pooling(path: &Path) -> Result<Pooling> {
  let cfg: PoolingConfig = serde_json::from_str(&fs::read_to_string(path)?)?;
  Ok(if cfg.pooling_mode_cls_token {
    Pooling::Cls
  } else if cfg.pooling_mode_lasttoken {
    Pooling::LastToken
  } else {
    Pooling::Mean
  })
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
mod tests {
  use tempfile::tempdir;

  use super::*;

  fn write(dir: &Path, name: &str, body: &str) {
    let path = dir.join(name);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, body).unwrap();
  }

  #[test]
  fn discovers_single_safetensors_and_optional_files() {
    let dir = tempdir().unwrap();
    write(dir.path(), "config.json", r#"{"model_type":"bert"}"#);
    write(dir.path(), "tokenizer.json", "{}");
    write(dir.path(), "tokenizer_config.json", "{}");
    write(dir.path(), "model.safetensors", "");
    write(
      dir.path(),
      "1_Pooling/config.json",
      r#"{"pooling_mode_cls_token":true}"#,
    );
    let files = discover(dir.path()).unwrap();
    assert_eq!(files.weights, vec![dir.path().join("model.safetensors")]);
    assert!(files.pooling_config.is_some());
    assert!(files.modules.is_none());
    assert!(files.tokenizer_config.is_some());
    assert_eq!(read_model_type(&files.config).unwrap(), "bert");
    assert_eq!(
      read_pooling(files.pooling_config.as_ref().unwrap()).unwrap(),
      Pooling::Cls
    );
  }

  #[test]
  fn discovers_sharded_weights_in_order() {
    let dir = tempdir().unwrap();
    write(dir.path(), "config.json", r#"{"model_type":"bert"}"#);
    write(dir.path(), "tokenizer.json", "{}");
    write(
      dir.path(),
      "model.safetensors.index.json",
      r#"{"weight_map":{"a":"model-00002-of-00002.safetensors","b":"model-00001-of-00002.safetensors","c":"model-00001-of-00002.safetensors"}}"#,
    );
    let files = discover(dir.path()).unwrap();
    assert_eq!(
      files.weights,
      vec![
        dir.path().join("model-00001-of-00002.safetensors"),
        dir.path().join("model-00002-of-00002.safetensors")
      ]
    );
  }

  #[test]
  fn missing_config_is_reported() {
    let dir = tempdir().unwrap();
    write(dir.path(), "tokenizer.json", "{}");
    let err = discover(dir.path()).unwrap_err();
    assert!(matches!(err, CanddingError::MissingFile(p) if p.ends_with("config.json")));
  }

  #[test]
  fn pooling_variants() {
    let dir = tempdir().unwrap();
    write(
      dir.path(),
      "mean.json",
      r#"{"pooling_mode_mean_tokens":true}"#,
    );
    write(
      dir.path(),
      "last.json",
      r#"{"pooling_mode_lasttoken":true}"#,
    );
    write(dir.path(), "empty.json", "{}");
    assert_eq!(
      read_pooling(&dir.path().join("mean.json")).unwrap(),
      Pooling::Mean
    );
    assert_eq!(
      read_pooling(&dir.path().join("last.json")).unwrap(),
      Pooling::LastToken
    );
    assert_eq!(
      read_pooling(&dir.path().join("empty.json")).unwrap(),
      Pooling::Mean
    );
  }

  #[test]
  fn discovers_dense_directories_in_module_order() {
    let dir = tempdir().unwrap();
    write(dir.path(), "config.json", r#"{"model_type":"gemma3_text"}"#);
    write(dir.path(), "tokenizer.json", "{}");
    write(dir.path(), "model.safetensors", "");
    write(
      dir.path(),
      "modules.json",
      r#"[{"idx":0,"name":"0","path":"","type":"sentence_transformers.models.Transformer"},{"idx":1,"name":"1","path":"1_Pooling","type":"sentence_transformers.models.Pooling"},{"idx":2,"name":"2","path":"2_Dense","type":"sentence_transformers.models.Dense"},{"idx":3,"name":"3","path":"3_Dense","type":"sentence_transformers.models.Dense"},{"idx":4,"name":"4","path":"4_Normalize","type":"sentence_transformers.models.Normalize"}]"#,
    );
    for name in ["2_Dense", "3_Dense"] {
      write(dir.path(), &format!("{name}/config.json"), "{}");
      write(dir.path(), &format!("{name}/model.safetensors"), "");
    }
    let files = discover(dir.path()).unwrap();
    assert_eq!(
      files.dense_dirs,
      vec![dir.path().join("2_Dense"), dir.path().join("3_Dense")]
    );
    fs::remove_file(dir.path().join("3_Dense/model.safetensors")).unwrap();
    assert!(matches!(
      discover(dir.path()).unwrap_err(),
      CanddingError::MissingFile(p) if p.ends_with("3_Dense/model.safetensors")
    ));
  }

  #[test]
  fn modules_and_normalize() {
    let dir = tempdir().unwrap();
    write(
      dir.path(),
      "modules.json",
      r#"[{"idx":0,"name":"0","path":"","type":"sentence_transformers.models.Transformer"},{"idx":1,"name":"1","path":"1_Pooling","type":"sentence_transformers.models.Pooling"},{"idx":2,"name":"2","path":"2_Normalize","type":"sentence_transformers.models.Normalize"}]"#,
    );
    let modules = read_modules(&dir.path().join("modules.json")).unwrap();
    assert_eq!(modules.len(), 3);
    assert_eq!(modules[1].path, "1_Pooling");
    assert!(has_normalize(&modules));
    assert!(!has_normalize(&modules[..2]));
  }
}
