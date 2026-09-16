use tempfile::tempdir;

use super::*;

fn write(dir: &Path, name: &str, body: &str) {
  let path = dir.join(name);
  fs::create_dir_all(path.parent().unwrap()).unwrap();
  fs::write(path, body).unwrap();
}

fn architecture_of(body: &str) -> String {
  let dir = tempdir().unwrap();
  write(dir.path(), "config.json", body);
  read_architecture(&dir.path().join("config.json")).unwrap()
}

/// All six `jinaai/jina-embeddings-v2-*` repositories declare `"model_type": "bert"`, the same string the
/// thirteen phase-0 BERT entries and `intfloat/multilingual-e5-small` carry. The discriminator that is in every
/// one of the six and in no BERT checkpoint is `"position_embedding_type": "alibi"`, and it is not a decoration:
/// `JinaBertEmbeddings.__init__` reads it and builds `self.position_embeddings` only when it is not `"alibi"`,
/// so the string decides whether a position table exists at all.
#[test]
fn an_alibi_bert_resolves_to_the_jina_bert_architecture() {
  assert_eq!(
    architecture_of(r#"{"model_type":"bert","position_embedding_type":"alibi"}"#),
    "jina_bert"
  );
}

/// A BERT checkpoint has no `position_embedding_type` at all or declares `"absolute"`, and both must keep
/// resolving to `bert`. Widening the arm to `model_type == "bert"` alone would move all fourteen registered BERT
/// entries onto a family that cannot load them.
#[test]
fn a_plain_bert_keeps_its_model_type() {
  assert_eq!(architecture_of(r#"{"model_type":"bert"}"#), "bert");
  assert_eq!(
    architecture_of(r#"{"model_type":"bert","position_embedding_type":"absolute"}"#),
    "bert"
  );
}

/// Every other family's key is its `model_type` unchanged, and a `position_embedding_type` on a checkpoint that
/// is not a BERT never changes the answer.
#[test]
fn other_families_keep_their_model_type() {
  assert_eq!(
    architecture_of(r#"{"model_type":"xlm-roberta"}"#),
    "xlm-roberta"
  );
  assert_eq!(architecture_of(r#"{"model_type":"mpnet"}"#), "mpnet");
  assert_eq!(
    architecture_of(r#"{"model_type":"gemma3_text"}"#),
    "gemma3_text"
  );
  assert_eq!(
    architecture_of(r#"{"model_type":"roformer","position_embedding_type":"alibi"}"#),
    "roformer"
  );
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
  assert_eq!(read_architecture(&files.config).unwrap(), "bert");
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
  write(dir.path(), "sparse_linear.pt", "");
  let files = discover(dir.path()).unwrap();
  assert_eq!(files.weights, vec![dir.path().join("pytorch_model.bin")]);
  assert_eq!(
    files.sparse_linear,
    Some(dir.path().join("sparse_linear.pt"))
  );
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

/// sentence-transformers has six pooling modes and candding implements three. Falling back to a mean for one of
/// the other three answers with a vector the repository does not describe, under the name of a model that is
/// right: `pooling_mode_max_tokens`, `pooling_mode_weightedmean_tokens` and `pooling_mode_mean_sqrt_len_tokens`
/// are all real settings that real repositories ship.
#[test]
fn a_pooling_mode_candding_does_not_implement_is_refused() {
  let dir = tempdir().unwrap();
  let path = dir.path().join("config.json");
  for mode in [
    "pooling_mode_max_tokens",
    "pooling_mode_weightedmean_tokens",
    "pooling_mode_mean_sqrt_len_tokens",
  ] {
    write(
      dir.path(),
      "config.json",
      &format!(r#"{{"word_embedding_dimension":384,"{mode}":true}}"#),
    );
    let err = read_pooling(&path).unwrap_err();
    assert!(
      matches!(err, CanddingError::UnsupportedPooling(_)),
      "{mode}: {err}"
    );
    assert!(err.to_string().contains(mode), "{err}");
  }
  write(
    dir.path(),
    "config.json",
    r#"{"pooling_mode_cls_token":true,"pooling_mode_max_tokens":false}"#,
  );
  assert_eq!(
    read_pooling(&path).unwrap(),
    Pooling::Cls,
    "a mode written false is not a request"
  );
  write(dir.path(), "config.json", "{}");
  assert_eq!(
    read_pooling(&path).unwrap(),
    Pooling::Mean,
    "an empty config still means mean"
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

/// `modules.json` is the pipeline the repository publishes, and a type candding does not run was dropped on the
/// floor: an `LSTM`, a `CNN` or a `WeightedLayerPooling` between the transformer and the pooling head changes the
/// vectors, and the loader carried on as though the file had not named it.
#[test]
fn a_modules_json_entry_candding_does_not_implement_is_refused() {
  let dir = tempdir().unwrap();
  write(dir.path(), "config.json", r#"{"model_type":"bert"}"#);
  write(dir.path(), "tokenizer.json", "{}");
  write(dir.path(), "model.safetensors", "");
  write(
    dir.path(),
    "modules.json",
    r#"[{"idx":0,"name":"0","path":"","type":"sentence_transformers.models.Transformer"},{"idx":1,"name":"1","path":"1_LSTM","type":"sentence_transformers.models.LSTM"},{"idx":2,"name":"2","path":"2_Pooling","type":"sentence_transformers.models.Pooling"}]"#,
  );
  let err = discover(dir.path()).unwrap_err();
  assert!(matches!(err, CanddingError::UnsupportedModule(_)), "{err}");
  assert!(
    err
      .to_string()
      .contains("sentence_transformers.models.LSTM"),
    "{err}"
  );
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
