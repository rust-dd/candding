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
fn discovers_a_torch_pickle_when_there_is_no_safetensors() {
  let dir = tempdir().unwrap();
  write(dir.path(), "config.json", r#"{"model_type":"xlm-roberta"}"#);
  write(dir.path(), "tokenizer.json", "{}");
  write(dir.path(), "pytorch_model.bin", "");
  let files = discover(dir.path()).unwrap();
  assert_eq!(files.weights, vec![dir.path().join("pytorch_model.bin")]);
}

#[test]
fn missing_weights_name_every_candidate() {
  let dir = tempdir().unwrap();
  write(dir.path(), "config.json", r#"{"model_type":"bert"}"#);
  write(dir.path(), "tokenizer.json", "{}");
  let message = discover(dir.path()).unwrap_err().to_string();
  for candidate in [
    "model.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
  ] {
    assert!(message.contains(candidate), "{message}");
  }
}

/// Deleting and refetching is the remedy for a registered id only. For a caller-supplied descriptor or a local
/// directory the builder asks `registry::weights_format` for the include patterns, that answers `Safetensors` for
/// an id the catalog does not carry, and a pickle-only repository therefore fetches configs without weights; the
/// refetch reproduces this error rather than clearing it. The message has to name the remedy that does work.
#[test]
fn missing_weights_names_the_remedy_a_refetch_cannot_supply() {
  let dir = tempdir().unwrap();
  write(dir.path(), "config.json", r#"{"model_type":"xlm-roberta"}"#);
  write(dir.path(), "tokenizer.json", "{}");
  let message = discover(dir.path()).unwrap_err().to_string();
  assert!(message.contains("fetch the model again"), "{message}");
  assert!(
    message.contains("hf download") && message.contains("--include \"pytorch_model.bin\""),
    "{message}"
  );
  assert!(
    message.contains(&format!("--local-dir {}", dir.path().display())),
    "the remedy must name this directory, or the download lands in the hub cache: {message}"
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
