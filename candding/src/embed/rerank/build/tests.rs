use super::*;
use crate::models::RerankHead;
use crate::models::Unembedding;
use crate::models::jina_bert::AlibiSlopeVariant;
use crate::models::xlm_roberta_flash::PositionScheme;
use crate::registry;
use crate::registry::BackendSupport;
use crate::registry::Family;
use crate::registry::WeightsFormat;
use crate::registry::rerank::RerankInput;
use crate::rerank::ScoreActivation;
use crate::tokenizer::PairTruncationPolicy;

fn row(cpu: Support, metal: Support, cuda: Support) -> BackendSupport {
  BackendSupport { cpu, metal, cuda }
}

/// One hand-built axis carrying all three shapes a row can take: f32 verified, f16 refused on the processor
/// alone, bf16 refused on every device.
fn axis() -> DtypeBackendSupport {
  DtypeBackendSupport {
    f32: row(Support::Verified, Support::Verified, Support::Untested),
    f16: row(Support::Unsupported, Support::Verified, Support::Untested),
    bf16: row(
      Support::Unsupported,
      Support::Unsupported,
      Support::Unsupported,
    ),
  }
}

#[test]
fn a_cpu_only_unsupported_cell_is_refused_on_the_cpu_as_accelerator_only() {
  let err = reject_unsupported_rerank_dtype("m", DType::F16, axis(), &Device::Cpu).unwrap_err();
  assert!(
    matches!(
      err,
      CanddingError::UnsupportedOnDevice {
        backend: Backend::Cpu,
        dtype: DType::F16,
        ..
      }
    ),
    "{err}"
  );
  let message = err.to_string();
  assert!(message.contains("accelerator-only"), "{message}");
  assert!(!message.contains("NaN"), "{message}");
}

#[test]
fn a_dtype_unsupported_on_every_device_is_refused_as_unsupported() {
  let err = reject_unsupported_rerank_dtype("m", DType::BF16, axis(), &Device::Cpu).unwrap_err();
  assert!(
    matches!(&err, CanddingError::UnsupportedDtype { model, dtype: DType::BF16 } if model == "m"),
    "{err}"
  );
}

#[test]
fn a_verified_cell_passes() {
  assert!(reject_unsupported_rerank_dtype("m", DType::F32, axis(), &Device::Cpu).is_ok());
}

/// `BAAI/bge-reranker-base` through the rows the registry derives for it: F16 and BF16 both refused on the
/// processor alone, as accelerator-only.
#[test]
fn bge_reranker_base_is_refused_through_its_registered_rows() {
  let descriptor = registry::rerank::lookup("BAAI/bge-reranker-base").expect("registered");
  let rows = descriptor.dtype_backends;
  let f16 =
    reject_unsupported_rerank_dtype("BAAI/bge-reranker-base", DType::F16, rows, &Device::Cpu);
  assert!(matches!(
    f16,
    Err(CanddingError::UnsupportedOnDevice {
      backend: Backend::Cpu,
      dtype: DType::F16,
      ..
    })
  ));
  let bf16 =
    reject_unsupported_rerank_dtype("BAAI/bge-reranker-base", DType::BF16, rows, &Device::Cpu);
  assert!(matches!(
    bf16,
    Err(CanddingError::UnsupportedOnDevice {
      backend: Backend::Cpu,
      dtype: DType::BF16,
      ..
    })
  ));
}

/// A descriptor whose four conventions all differ from the value a hardcoded default would supply: the head is
/// not `BertPooler`, the activation not `Identity`, and neither the variant nor the position scheme `None`, so
/// replacing any one field with a constant, or dropping the variant or the scheme, fails its own assertion.
#[test]
fn conventions_from_descriptor_carries_every_field_without_hardcoding_one() {
  let descriptor = RerankDescriptor {
    id: "org/stub".to_string(),
    family: Family::JinaBert,
    head: RerankHead::RobertaClassificationHead,
    default_max_length: 512,
    score_activation: ScoreActivation::Sigmoid,
    input: RerankInput::Pair {
      truncation: PairTruncationPolicy::PreserveQueryToThreeQuarters,
    },
    alibi_variant: Some(AlibiSlopeVariant::HalvedInterpolatedTail),
    position_scheme: Some(PositionScheme::Absolute),
    default_dtype: DType::F32,
    backends: BackendSupport::untested(),
    dtype_backends: DtypeBackendSupport::untested(),
    license: "unknown".to_string(),
    size_gb: 0.0,
    phase: u8::MAX,
    weights: WeightsFormat::Safetensors,
    gated: false,
  };
  let conventions = conventions_from_descriptor(&descriptor);
  assert_eq!(
    conventions.head,
    RerankHead::RobertaClassificationHead,
    "head must carry through"
  );
  assert_eq!(
    conventions.score_activation,
    ScoreActivation::Sigmoid,
    "score_activation must carry through"
  );
  assert_eq!(
    conventions.alibi_variant,
    Some(AlibiSlopeVariant::HalvedInterpolatedTail),
    "alibi_variant must carry through"
  );
  assert_eq!(
    conventions.position_scheme,
    Some(PositionScheme::Absolute),
    "position_scheme must carry through"
  );
}

/// A flash entry dispatches on the flash family's key, `Family::XlmRobertaFlash`'s serde name, without reading
/// `config.json`, which no checkpoint of that family gives a `model_type`: the path handed here does not exist. Any
/// other family reads the file, and fails on a missing one.
#[test]
fn a_flash_entry_dispatches_by_its_family_without_reading_config_json() {
  let mut descriptor = registry::rerank::lookup("BAAI/bge-reranker-base").expect("registered");
  let missing = std::path::Path::new("/nonexistent/candding/config.json");
  descriptor.family = Family::XlmRobertaFlash;
  assert_eq!(
    architecture(&descriptor, missing).unwrap(),
    xlm_roberta_flash::ARCHITECTURE
  );
  assert_eq!(
    serde_json::to_value(Family::XlmRobertaFlash).unwrap(),
    xlm_roberta_flash::ARCHITECTURE
  );
  descriptor.family = Family::XlmRoberta;
  assert!(matches!(
    architecture(&descriptor, missing),
    Err(CanddingError::Io(_))
  ));
  let dir = tempfile::tempdir().unwrap();
  let config = dir.path().join("config.json");
  std::fs::write(&config, r#"{"model_type": "xlm-roberta"}"#).unwrap();
  assert_eq!(architecture(&descriptor, &config).unwrap(), "xlm-roberta");
}

/// The registered jina reranker's descriptor maps onto its own sigmoid and halved slopes, the two conventions a
/// mapping that fell back to a default would lose for exactly this checkpoint.
#[test]
fn the_registered_jina_reranker_maps_onto_its_own_conventions() {
  let descriptor = registry::rerank::lookup("jinaai/jina-reranker-v1-tiny-en").expect("registered");
  assert_eq!(
    conventions_from_descriptor(&descriptor),
    RerankConventions {
      head: RerankHead::BertPooler,
      score_activation: ScoreActivation::Sigmoid,
      alibi_variant: Some(AlibiSlopeVariant::HalvedInterpolatedTail),
      position_scheme: None,
    }
  );
}

/// The registered flash reranker's descriptor maps onto its classification head, its sigmoid and its absolute
/// position scheme, the three conventions its load reads beside the windowed input its tokenizer reads.
#[test]
fn the_registered_flash_reranker_maps_onto_its_own_conventions() {
  let descriptor =
    registry::rerank::lookup("jinaai/jina-reranker-v2-base-multilingual").expect("registered");
  assert_eq!(
    conventions_from_descriptor(&descriptor),
    RerankConventions {
      head: RerankHead::RobertaClassificationHead,
      score_activation: ScoreActivation::Sigmoid,
      alibi_variant: None,
      position_scheme: Some(PositionScheme::Absolute),
    }
  );
}

/// The logit-score head's token ids and unembedding are part of the head the mapping copies, not a default it
/// supplies: descriptors that differ only in their ids or their tie map onto different heads, each carrying its own.
#[test]
fn conventions_from_descriptor_carries_the_logit_score_ids_and_tie() {
  let registered =
    registry::rerank::lookup("cross-encoder/ms-marco-MiniLM-L6-v2").expect("registered");
  for (true_token_id, false_token_id) in [(9693, 2152), (2152, 9693), (7, 11)] {
    for unembedding in [Unembedding::Tied, Unembedding::Untied] {
      let head = RerankHead::LogitScore {
        true_token_id,
        false_token_id,
        unembedding,
      };
      let descriptor = RerankDescriptor {
        head,
        ..registered.clone()
      };
      assert_eq!(conventions_from_descriptor(&descriptor).head, head);
    }
  }
}

/// A cell refused on one accelerator alone, the 4B's Metal F32 after a run past its ceiling, is refused there and
/// nowhere else: the processor's pending run of the same dtype still builds, and so does CUDA's untested one.
#[test]
fn a_cell_refused_on_one_accelerator_alone_is_refused_there_and_nowhere_else() {
  let f32 = row(Support::Pending, Support::Unsupported, Support::Untested);
  assert!(refuse_on("m", DType::F32, f32, Backend::Cpu).is_ok());
  assert!(refuse_on("m", DType::F32, f32, Backend::Cuda).is_ok());
  match refuse_on("m", DType::F32, f32, Backend::Metal) {
    Err(err @ CanddingError::UnsupportedOnDevice { .. }) => {
      let message = err.to_string();
      assert!(message.contains("f32 for this checkpoint"), "{message}");
      assert!(message.contains("unsupported there"), "{message}");
      let CanddingError::UnsupportedOnDevice {
        model,
        backend,
        dtype,
      } = err
      else {
        unreachable!()
      };
      assert_eq!(
        (model.as_str(), backend, dtype),
        ("m", Backend::Metal, DType::F32)
      );
    }
    other => panic!("a Metal-only refusal must refuse Metal: {other:?}"),
  }
}

/// Each backend reads its own cell: a dtype every cell refuses is refused on every backend with the dtype-wide
/// error, and a refusal on the processor alone reaches the processor alone.
#[test]
fn each_backend_reads_its_own_cell() {
  let (v, u, t) = (Support::Verified, Support::Unsupported, Support::Untested);
  for backend in [Backend::Cpu, Backend::Metal, Backend::Cuda] {
    let refused = refuse_on("m", DType::BF16, row(u, u, u), backend);
    assert!(
      matches!(
        refused,
        Err(CanddingError::UnsupportedDtype {
          dtype: DType::BF16,
          ..
        })
      ),
      "{backend:?}: {refused:?}"
    );
  }
  for (refused_on, row) in [
    (Backend::Cpu, row(u, v, t)),
    (Backend::Metal, row(v, u, t)),
    (Backend::Cuda, row(v, t, u)),
  ] {
    for backend in [Backend::Cpu, Backend::Metal, Backend::Cuda] {
      let refused = refuse_on("m", DType::F16, row, backend);
      if backend == refused_on {
        assert!(
          matches!(refused, Err(CanddingError::UnsupportedOnDevice { backend: b, dtype: DType::F16, .. }) if b == backend),
          "{backend:?}: {refused:?}"
        );
      } else {
        assert!(
          refused.is_ok(),
          "{refused_on:?} alone refuses, not {backend:?}"
        );
      }
    }
  }
}
