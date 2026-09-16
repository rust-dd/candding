use candle_core::Device;
use candle_core::Tensor;
use tempfile::tempdir;

use super::*;
use crate::models::EncoderInput;

/// A descriptor reads nothing from an encoder but its two sizes.
struct StubEncoder(usize);

impl Encoder for StubEncoder {
  fn forward(&self, _input: &EncoderInput) -> Result<Tensor> {
    unreachable!("a descriptor never runs the encoder")
  }

  fn hidden_size(&self) -> usize {
    384
  }

  fn max_position_embeddings(&self) -> usize {
    self.0
  }
}

/// A repository publishes the length it was trained for in `sentence_bert_config.json`, and pooling and
/// normalization already come from the repository's own files. `sentence-transformers/all-MiniLM-L6-v2` says 256
/// while its position table holds 512.
#[test]
fn a_snapshot_descriptor_takes_its_max_length_from_sentence_bert_config() {
  let dir = tempdir().unwrap();
  fs::write(dir.path().join("config.json"), r#"{"model_type":"bert"}"#).unwrap();
  fs::write(dir.path().join("tokenizer.json"), "{}").unwrap();
  fs::write(dir.path().join("model.safetensors"), "").unwrap();
  let descriptor = |encoder: &dyn Encoder| {
    let files = loader::discover(dir.path(), loader::Pipeline::Dense).unwrap();
    descriptor_from_snapshot("local", Family::Bert, &files, encoder, &[]).unwrap()
  };
  assert_eq!(
    descriptor(&StubEncoder(512)).default_max_length,
    512,
    "without the file the rule is min(max_position_embeddings, 512)"
  );
  fs::write(
    dir.path().join("sentence_bert_config.json"),
    r#"{"max_seq_length": 256, "do_lower_case": false}"#,
  )
  .unwrap();
  assert_eq!(descriptor(&StubEncoder(512)).default_max_length, 256);
  fs::write(
    dir.path().join("sentence_bert_config.json"),
    r#"{"max_seq_length": 8192}"#,
  )
  .unwrap();
  assert_eq!(
    descriptor(&StubEncoder(512)).default_max_length,
    512,
    "the position table still caps it"
  );
}

/// `registry::lookup` matches an id case-insensitively and the hub cache directory name is case-sensitive, so a
/// variant spelling found its entry and then downloaded the whole repository a second time beside the copy the
/// canonical spelling had already fetched.
#[test]
fn a_registered_id_is_resolved_by_its_canonical_spelling() {
  let canonical = "BAAI/bge-small-en-v1.5";
  assert_ne!(
    hub::cache::repo_dir_name("baai/BGE-small-en-v1.5"),
    hub::cache::repo_dir_name(canonical),
    "the cache directory is case-sensitive: this is the second tree a variant would fetch"
  );
  for spec in [
    canonical,
    "baai/BGE-small-en-v1.5",
    "BAAI/BGE-SMALL-EN-V1.5",
  ] {
    assert!(registry::lookup(spec).is_some(), "{spec} finds the entry");
    assert_eq!(
      canonical_source(spec, "main"),
      ModelSource::Hub {
        repo_id: canonical.to_string(),
        revision: "main".to_string(),
      },
      "{spec}"
    );
  }
  assert_eq!(
    canonical_source("org/unregistered", "v2"),
    ModelSource::Hub {
      repo_id: "org/unregistered".to_string(),
      revision: "v2".to_string(),
    },
    "an id the registry does not carry keeps the caller's spelling"
  );
  let dir = tempdir().unwrap();
  assert_eq!(
    canonical_source(dir.path().to_str().unwrap(), "main"),
    ModelSource::Local(dir.path().to_path_buf()),
    "a local directory is not a repository id"
  );
}

#[test]
fn explicit_bf16_on_cpu_is_rejected() {
  assert!(matches!(
    resolve_dtype("m", Some(DType::BF16), DType::F32, &Device::Cpu),
    Err(CanddingError::UnsupportedOnDevice { .. })
  ));
}

#[test]
fn default_bf16_on_cpu_falls_back_to_f32() {
  assert_eq!(
    resolve_dtype("m", None, DType::BF16, &Device::Cpu).unwrap(),
    DType::F32
  );
}

#[test]
fn a_dtype_the_catalog_marks_unsupported_is_rejected() {
  let dtypes = DtypeSupport {
    f32: Support::Verified,
    f16: Support::Unsupported,
    bf16: Support::Verified,
  };
  let err = reject_unsupported_dtype("m", DType::F16, dtypes, &Device::Cpu).unwrap_err();
  assert!(
    matches!(err, CanddingError::UnsupportedDtype { .. }),
    "{err}"
  );
  assert!(err.to_string().contains("f16"), "{err}");
  assert!(reject_unsupported_dtype("m", DType::BF16, dtypes, &Device::Cpu).is_ok());
}

/// The two jina-embeddings-v2 checkpoints whose f16 returns NaN on candle's CPU matmul are refused there and
/// allowed everywhere else, which is the combination `DtypeSupport` cannot express: their f16 is `Verified` on
/// the accelerator's evidence, so the flat status says yes and only the device makes it wrong. An id the
/// registry does not carry has no entry to consult and is unaffected.
#[test]
fn an_accelerator_only_dtype_is_refused_on_the_cpu_and_nowhere_else() {
  let dtypes = DtypeSupport::verified();
  for id in [
    "jinaai/jina-embeddings-v2-base-de",
    "jinaai/jina-embeddings-v2-base-zh",
  ] {
    let err = reject_unsupported_dtype(id, DType::F16, dtypes, &Device::Cpu).unwrap_err();
    assert!(
      matches!(err, CanddingError::UnsupportedOnDevice { .. }),
      "{err}"
    );
    assert!(err.to_string().contains("NaN"), "{err}");
    assert!(
      reject_unsupported_dtype(id, DType::F32, dtypes, &Device::Cpu).is_ok(),
      "only f16 is refused"
    );
  }
  for id in [
    "jinaai/jina-embeddings-v2-base-es",
    "jinaai/jina-embeddings-v2-small-en",
    "an-id-the-registry-does-not-carry",
  ] {
    assert!(
      reject_unsupported_dtype(id, DType::F16, dtypes, &Device::Cpu).is_ok(),
      "{id} computes f16 on the cpu"
    );
  }
}

#[test]
fn other_dtypes_resolve_as_given() {
  assert_eq!(
    resolve_dtype("m", Some(DType::F16), DType::F32, &Device::Cpu).unwrap(),
    DType::F16
  );
  assert_eq!(
    resolve_dtype("m", None, DType::F32, &Device::Cpu).unwrap(),
    DType::F32
  );
}
