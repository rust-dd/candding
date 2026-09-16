//! Error messages that name their candidates or their remedy: which files `discover` looked for and did not
//! find, and what a caller gets told for a `pooling_mode_*` or a `modules.json` entry candding does not
//! implement.

use super::*;

#[test]
fn missing_weights_name_every_candidate() {
  let dir = tempdir().unwrap();
  write(dir.path(), "config.json", r#"{"model_type":"bert"}"#);
  write(dir.path(), "tokenizer.json", "{}");
  let message = discover(dir.path(), Pipeline::Dense)
    .unwrap_err()
    .to_string();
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
  let message = discover(dir.path(), Pipeline::Dense)
    .unwrap_err()
    .to_string();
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
  let err = discover(dir.path(), Pipeline::Dense).unwrap_err();
  assert!(matches!(err, CanddingError::MissingFile(p) if p.ends_with("config.json")));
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
  let err = discover(dir.path(), Pipeline::Dense).unwrap_err();
  assert!(matches!(err, CanddingError::UnsupportedModule(_)), "{err}");
  assert!(
    err
      .to_string()
      .contains("sentence_transformers.models.LSTM"),
    "{err}"
  );
}
