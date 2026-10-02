use std::path::PathBuf;

use tempfile::tempdir;

use super::*;
use crate::embed::synthetic;
use crate::registry::Backend;
use crate::registry::Catalog;

mod snapshot;

/// The registry matches an id case-insensitively and the cache directory name is case-sensitive, so a variant
/// spelling has to resolve to the canonical one or it downloads the repository a second time.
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
    assert!(
      registry::dense::lookup(spec).is_some(),
      "{spec} finds the entry"
    );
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

/// An id only another catalog carries is refused by name, with the builder that loads it, before `build` resolves
/// anything, and a supplied descriptor does not lift the refusal: one id per catalog, `Qdrant/bm25` as the sparse
/// catalog's entry without an encoder, and a reranker in a variant spelling. The descriptor is a dense entry's,
/// under which a reranker's or a ColBERT checkpoint's encoder would otherwise load and return a mean-pooled vector.
#[test]
fn an_id_only_another_catalog_carries_is_refused_before_anything_is_fetched() {
  let dense =
    registry::dense::lookup("sentence-transformers/all-MiniLM-L6-v2").expect("registered");
  for (spec, expected, catalog, entry_point) in [
    (
      "cross-encoder/ms-marco-MiniLM-L6-v2",
      Catalog::Rerank,
      "rerank",
      "`TextCrossEncoder::builder` (`candding rerank`)",
    ),
    (
      "CROSS-ENCODER/ms-marco-minilm-l6-v2",
      Catalog::Rerank,
      "rerank",
      "`TextCrossEncoder::builder` (`candding rerank`)",
    ),
    (
      "prithivida/Splade_PP_en_v1",
      Catalog::Sparse,
      "sparse",
      "`SparseTextEmbedding::builder` (`candding embed --sparse`)",
    ),
    (
      "colbert-ir/colbertv2.0",
      Catalog::MultiVector,
      "multi-vector",
      "`MultiVectorTextEmbedding::builder` (`candding embed --multi-vector`)",
    ),
    (
      "Qdrant/bm25",
      Catalog::Bm25,
      "sparse",
      "`Bm25TextEmbedding::builder`",
    ),
  ] {
    for descriptor in [None, Some(dense.clone())] {
      let label = format!("{spec}, descriptor supplied: {}", descriptor.is_some());
      let mut builder = TextEmbedding::builder(spec).device(Device::Cpu);
      if let Some(descriptor) = descriptor {
        builder = builder.descriptor(descriptor);
      }
      match builder.build() {
        Err(err @ CanddingError::NonDenseModel { .. }) => {
          let message = err.to_string();
          assert!(
            matches!(&err, CanddingError::NonDenseModel { model, catalog } if model == spec && *catalog == expected),
            "{label}: {err:?}"
          );
          assert!(message.contains(spec), "{label}: {message}");
          assert!(
            message.contains(&format!("the {catalog} catalog")),
            "{label}: {message}"
          );
          assert!(message.contains(entry_point), "{label}: {message}");
        }
        Ok(_) => panic!("{label}: must be refused by the dense builder"),
        Err(other) => panic!("{label}: unexpected error: {other}"),
      }
    }
  }
}

/// A local directory is a path, not a registry id, so it is not refused as another catalog's id even under a name
/// that spells one, while the same string as a hub id is.
#[test]
fn a_local_directory_is_not_refused_as_another_catalogs_id() {
  let spec = "cross-encoder/ms-marco-MiniLM-L6-v2";
  assert!(refuse_another_catalogs_id(spec, &ModelSource::Local(PathBuf::from(spec))).is_ok());
  let hub = ModelSource::Hub {
    repo_id: spec.to_string(),
    revision: "main".to_string(),
  };
  assert!(matches!(
    refuse_another_catalogs_id(spec, &hub),
    Err(CanddingError::NonDenseModel {
      catalog: Catalog::Rerank,
      ..
    })
  ));
}

/// An id the dense catalog carries is the dense builder's to load even when another catalog carries it too, and an
/// id no catalog carries keeps the unregistered-snapshot fallback: `build` goes on to the files and fails there,
/// for an empty directory, on the missing `config.json`, with a supplied descriptor as without one.
#[test]
fn dense_and_unregistered_ids_are_not_refused() {
  for spec in [
    "BAAI/bge-m3",
    "sentence-transformers/all-MiniLM-L6-v2",
    "jinaai/jina-embeddings-v2-small-en",
    "org/unregistered",
  ] {
    assert_eq!(registry::other_catalog(spec), None, "{spec}");
  }
  let dir = tempdir().unwrap();
  let dense =
    registry::dense::lookup("sentence-transformers/all-MiniLM-L6-v2").expect("registered");
  for descriptor in [None, Some(dense)] {
    let mut builder = TextEmbedding::builder(dir.path().to_str().unwrap()).device(Device::Cpu);
    if let Some(descriptor) = descriptor {
      builder = builder.descriptor(descriptor);
    }
    match builder.build() {
      Err(CanddingError::NonDenseModel { .. }) => panic!("a local directory is no catalog's id"),
      Err(CanddingError::MissingFile(path)) => assert!(path.ends_with("config.json"), "{path:?}"),
      Err(other) => panic!("unexpected error: {other}"),
      Ok(_) => panic!("an empty directory holds no model"),
    }
  }
}

/// A dtype the registry refuses on the CPU is refused by `build` before it resolves or reads anything: the spec
/// here is an empty directory, so `hub::resolve` (a local directory needs no fetch to begin with) trivially
/// succeeds either way, but `loader::discover` fails on the missing `config.json` the instant it runs, above. A
/// refusal reached only after that read would surface `CanddingError::MissingFile` instead of
/// `UnsupportedOnDevice`, which is exactly how this test would fail were the checks above ever moved back below
/// `hub::resolve` — the same ordering the real Qwen3-4B CPU F16 refusal skips a multi-gigabyte fetch to reach.
#[test]
fn a_dtype_the_registry_refuses_is_refused_before_anything_is_fetched() {
  let dir = tempdir().unwrap();
  let spec = dir.path().to_str().unwrap();
  let descriptor = registry::dense::lookup("Qwen/Qwen3-Embedding-4B").expect("registered");
  match TextEmbedding::builder(spec)
    .descriptor(descriptor)
    .device(Device::Cpu)
    .dtype(DType::F16)
    .build()
  {
    Err(CanddingError::UnsupportedOnDevice {
      model,
      backend,
      dtype,
    }) => {
      assert_eq!(model, spec);
      assert_eq!((backend, dtype), (Backend::Cpu, DType::F16));
    }
    Ok(_) => panic!("a CPU F16 request against a dtype the row refuses must be refused"),
    Err(other) => panic!("unexpected error: {other}"),
  }
}

/// `build` loads the weights in the dtype it resolves, read back from the loaded token embedding table: a
/// snapshot's F32 default, an explicit F16 and a descriptor's F16 default, on a zero-layer BERT.
#[test]
fn build_loads_the_weights_in_the_dtype_it_resolves() {
  let tensors = synthetic::zero_bert("", 16);
  let dir = synthetic::checkpoint(&synthetic::bert_config(16), "tiny_tokenizer.json", &tensors);
  let spec = dir.path().to_str().unwrap();
  let dtypes = |builder: TextEmbeddingBuilder| {
    let model = builder.device(Device::Cpu).build().unwrap();
    (model.dtype(), model.weights_dtype())
  };
  let snapshot = TextEmbedding::builder(spec)
    .device(Device::Cpu)
    .build()
    .unwrap();
  assert_eq!(
    (snapshot.dtype(), snapshot.weights_dtype()),
    (DType::F32, DType::F32)
  );
  let explicit = TextEmbedding::builder(spec).dtype(DType::F16);
  assert_eq!(dtypes(explicit), (DType::F16, DType::F16));
  let mut descriptor = snapshot.descriptor().clone();
  descriptor.default_dtype = DType::F16;
  let default = TextEmbedding::builder(spec).descriptor(descriptor);
  assert_eq!(dtypes(default), (DType::F16, DType::F16));
}

// `resolve_dtype`/`reject_unsupported_dtype` moved to `builder::dtype`, along with their own tests, once wiring
// the per-device axis through the second function pushed this file toward the house 300-line cap.
