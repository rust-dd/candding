//! `discover`'s pipeline-aware module validation: which of `modules.json`'s entries each pipeline accepts, and that a module neither pipeline runs stays refused from both.

use super::*;

/// `prithivida/Splade_PP_en_v1`'s real `modules.json`, read from its cached snapshot (`762be6a7206e2f299182705972a65e5c46e62be2`) on 2026-09-16.
const SPLADE_MODULES: &str = r#"[{"idx":0,"name":"0","path":"","type":"sentence_transformers.sparse_encoder.models.MLMTransformer"},{"idx":1,"name":"1","path":"1_SpladePooling","type":"sentence_transformers.sparse_encoder.models.SpladePooling"}]"#;

/// `BAAI/bge-m3`'s real `modules.json`, read from its cached snapshot (`5617a9f61b028005a4858fdac845db406aefb181`) on 2026-09-16 — an ordinary dense-looking list with no `Dense` module and nothing sparse-specific in it at all.
const BGE_M3_MODULES: &str = r#"[{"idx":0,"name":"0","path":"","type":"sentence_transformers.models.Transformer"},{"idx":1,"name":"1","path":"1_Pooling","type":"sentence_transformers.models.Pooling"},{"idx":2,"name":"2","path":"2_Normalize","type":"sentence_transformers.models.Normalize"}]"#;

/// Proves SPLADE's own two module types — types no pipeline ran before this milestone's sparse head existed — are
/// now accepted when the sparse pipeline is the one asking, and that accepting them collects no `Dense`
/// directory, since SPLADE publishes none.
#[test]
fn splade_modules_are_accepted_by_the_sparse_pipeline() {
  let dir = tempdir().unwrap();
  write(dir.path(), "config.json", r#"{"model_type":"bert"}"#);
  write(dir.path(), "tokenizer.json", "{}");
  write(dir.path(), "model.safetensors", "");
  write(dir.path(), "modules.json", SPLADE_MODULES);
  let files = discover(dir.path(), Pipeline::Sparse).unwrap();
  assert_eq!(
    files.dense_dirs,
    Vec::<PathBuf>::new(),
    "SPLADE publishes no Dense module"
  );
}

/// Proves the same real SPLADE list is refused when the dense pipeline is the one asking, and that the error both
/// names the offending module and says the repository publishes a sparse pipeline — a caller who reaches this
/// from `TextEmbeddingBuilder` has to learn what to do from the message alone.
#[test]
fn splade_modules_are_refused_by_the_dense_pipeline_naming_the_module() {
  let dir = tempdir().unwrap();
  write(dir.path(), "config.json", r#"{"model_type":"bert"}"#);
  write(dir.path(), "tokenizer.json", "{}");
  write(dir.path(), "model.safetensors", "");
  write(dir.path(), "modules.json", SPLADE_MODULES);
  let err = discover(dir.path(), Pipeline::Dense).unwrap_err();
  assert!(
    matches!(
      err,
      CanddingError::SparseOnlyModule(ref m)
        if m == "sentence_transformers.sparse_encoder.models.MLMTransformer"
    ),
    "{err}"
  );
  let message = err.to_string();
  assert!(
    message.contains("sentence_transformers.sparse_encoder.models.MLMTransformer"),
    "{message}"
  );
  assert!(message.contains("sparse pipeline"), "{message}");
}

/// Proves a module neither pipeline runs — sentence-transformers' `LSTM`, between a `Transformer` and a
/// `Pooling` — stays refused from both, exactly as before this function learned its caller: the two sparse
/// names becoming acceptable to the sparse pipeline must not widen `UnsupportedModule`'s own refusal into a
/// per-pipeline concession.
#[test]
fn an_unrecognized_module_is_refused_by_both_pipelines() {
  let json = r#"[{"idx":0,"name":"0","path":"","type":"sentence_transformers.models.Transformer"},{"idx":1,"name":"1","path":"1_LSTM","type":"sentence_transformers.models.LSTM"},{"idx":2,"name":"2","path":"2_Pooling","type":"sentence_transformers.models.Pooling"}]"#;
  for pipeline in [Pipeline::Dense, Pipeline::Sparse] {
    let dir = tempdir().unwrap();
    write(dir.path(), "config.json", r#"{"model_type":"bert"}"#);
    write(dir.path(), "tokenizer.json", "{}");
    write(dir.path(), "model.safetensors", "");
    write(dir.path(), "modules.json", json);
    let err = discover(dir.path(), pipeline).unwrap_err();
    assert!(
      matches!(err, CanddingError::UnsupportedModule(ref m) if m == "sentence_transformers.models.LSTM"),
      "{pipeline:?}: {err}"
    );
  }
}

/// Proves `BAAI/bge-m3`'s real module list is accepted by both pipelines: it is already a Verified dense entry
/// and is also this milestone's second sparse model, reaching `discover` through `SparseTextEmbeddingBuilder` as
/// well as through the dense builder it always used, over the same unchanged list either way.
#[test]
fn a_bge_m3_shaped_module_list_is_accepted_by_both_pipelines() {
  for pipeline in [Pipeline::Dense, Pipeline::Sparse] {
    let dir = tempdir().unwrap();
    write(dir.path(), "config.json", r#"{"model_type":"xlm-roberta"}"#);
    write(dir.path(), "tokenizer.json", "{}");
    write(dir.path(), "pytorch_model.bin", "");
    write(dir.path(), "modules.json", BGE_M3_MODULES);
    let files = discover(dir.path(), pipeline).unwrap();
    assert_eq!(
      files.dense_dirs,
      Vec::<PathBuf>::new(),
      "{pipeline:?}: bge-m3 publishes no Dense module"
    );
  }
}

/// `Qwen/Qwen3-Reranker-0.6B`'s real `modules.json`, read from its cached snapshot
/// (`e61197ed45024b0ed8a2d74b80b4d909f1255473`); the 4B and 8B publish the same bytes.
const QWEN3_RERANKER_MODULES: &str = r#"[{"idx":0,"name":"0","path":"","type":"sentence_transformers.base.modules.transformer.Transformer"},{"idx":1,"name":"1","path":"1_LogitScore","type":"sentence_transformers.cross_encoder.modules.logit_score.LogitScore"}]"#;

fn discover_with(modules: &str, pipeline: Pipeline) -> Result<ModelFiles> {
  let dir = tempdir().unwrap();
  write(dir.path(), "config.json", r#"{"model_type":"qwen3"}"#);
  write(dir.path(), "tokenizer.json", "{}");
  write(dir.path(), "model.safetensors", "");
  write(dir.path(), "modules.json", modules);
  discover(dir.path(), pipeline)
}

/// The rerank pipeline runs the Qwen3 rerankers' `LogitScore` head, which the dense pipeline refuses by name.
#[test]
fn the_logit_score_module_is_accepted_by_the_rerank_pipeline_alone() {
  let files = discover_with(QWEN3_RERANKER_MODULES, Pipeline::Rerank).unwrap();
  assert!(files.dense_dirs.is_empty());
  for pipeline in [Pipeline::Dense, Pipeline::Sparse] {
    match discover_with(QWEN3_RERANKER_MODULES, pipeline) {
      Err(CanddingError::UnsupportedModule(module)) => assert!(module.ends_with(".LogitScore")),
      other => panic!("{pipeline:?}: {other:?}"),
    }
  }
}

/// No rerank head pools, projects or normalizes afterwards, so the rerank pipeline refuses those modules rather
/// than skipping them.
#[test]
fn the_rerank_pipeline_refuses_the_dense_modules() {
  match discover_with(BGE_M3_MODULES, Pipeline::Rerank) {
    Err(CanddingError::UnsupportedModule(module)) => assert!(module.ends_with(".Pooling")),
    other => panic!("{other:?}"),
  }
}
