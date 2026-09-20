//! Everything `discover` or a bare helper resolves beyond the weight files themselves: which architecture a
//! `config.json` names, which pooling mode a config requests, the `dense_dirs` a `modules.json` orders, and
//! whether `sparse_linear.pt`/`colbert_linear.pt` — `BAAI/bge-m3`'s own sparse and multi-vector head weights —
//! were there to find.

use super::*;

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
  let files = discover(dir.path(), Pipeline::Dense).unwrap();
  assert_eq!(
    files.dense_dirs,
    vec![dir.path().join("2_Dense"), dir.path().join("3_Dense")]
  );
  fs::remove_file(dir.path().join("3_Dense/model.safetensors")).unwrap();
  assert!(matches!(
    discover(dir.path(), Pipeline::Dense).unwrap_err(),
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

/// A snapshot with no `sparse_linear.pt` resolves `ModelFiles.sparse_linear` to `None` — the field a caller
/// checks before running `SparseHead::M3Linear`. Without this, a bug that populated the field regardless of the
/// file's presence would point a later read at a path nothing ever wrote, and nothing else in this suite would
/// notice: every other snapshot here also omits the file, but none of them look at this field.
#[test]
fn sparse_linear_is_none_when_absent() {
  let dir = tempdir().unwrap();
  write(dir.path(), "config.json", r#"{"model_type":"xlm-roberta"}"#);
  write(dir.path(), "tokenizer.json", "{}");
  write(dir.path(), "pytorch_model.bin", "");
  let files = discover(dir.path(), Pipeline::Dense).unwrap();
  assert_eq!(files.sparse_linear, None);
}

/// `sparse_linear.pt` alongside the dense checkpoint — `BAAI/bge-m3`'s real snapshot shape — resolves to its own
/// field, not folded into `weights`: the checkpoint and the sparse head are read through two different loaders
/// (`weights.rs`'s pickle backend for the one, `M3Sparse::load`'s own `PthTensors` read for the other).
#[test]
fn sparse_linear_is_some_when_present() {
  let dir = tempdir().unwrap();
  write(dir.path(), "config.json", r#"{"model_type":"xlm-roberta"}"#);
  write(dir.path(), "tokenizer.json", "{}");
  write(dir.path(), "pytorch_model.bin", "");
  write(dir.path(), "sparse_linear.pt", "");
  let files = discover(dir.path(), Pipeline::Dense).unwrap();
  assert_eq!(
    files.sparse_linear,
    Some(dir.path().join("sparse_linear.pt"))
  );
}

/// `colbert_linear.pt`'s own counterpart of `sparse_linear_is_none_when_absent`: a snapshot that has neither side
/// file resolves both to `None`, independently — the two are resolved by two separate `optional` calls, not one
/// shared lookup that could only ever agree with itself.
#[test]
fn colbert_linear_is_none_when_absent() {
  let dir = tempdir().unwrap();
  write(dir.path(), "config.json", r#"{"model_type":"xlm-roberta"}"#);
  write(dir.path(), "tokenizer.json", "{}");
  write(dir.path(), "pytorch_model.bin", "");
  let files = discover(dir.path(), Pipeline::Dense).unwrap();
  assert_eq!(files.colbert_linear, None);
}

/// `colbert_linear.pt` alongside the dense checkpoint and `sparse_linear.pt` — `BAAI/bge-m3`'s real snapshot
/// shape once a fetch brings every file this repository's two side heads need — resolves to its own field,
/// independently of `sparse_linear`: a snapshot can carry one without the other (the exact shape the reference
/// library's own loader treats as "neither head is real," `hub::PICKLE_INCLUDE_PATTERNS`'s own doc comment), and
/// `discover` reports each file's own presence rather than only their conjunction.
#[test]
fn colbert_linear_is_some_when_present_alongside_sparse_linear() {
  let dir = tempdir().unwrap();
  write(dir.path(), "config.json", r#"{"model_type":"xlm-roberta"}"#);
  write(dir.path(), "tokenizer.json", "{}");
  write(dir.path(), "pytorch_model.bin", "");
  write(dir.path(), "sparse_linear.pt", "");
  write(dir.path(), "colbert_linear.pt", "");
  let files = discover(dir.path(), Pipeline::Dense).unwrap();
  assert_eq!(
    files.sparse_linear,
    Some(dir.path().join("sparse_linear.pt"))
  );
  assert_eq!(
    files.colbert_linear,
    Some(dir.path().join("colbert_linear.pt"))
  );
}
