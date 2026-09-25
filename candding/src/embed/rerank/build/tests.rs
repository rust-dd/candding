use super::*;
use crate::models::RerankHead;
use crate::models::jina_bert::AlibiSlopeVariant;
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
    matches!(err, CanddingError::UnsupportedOnDevice { .. }),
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
    matches!(err, CanddingError::UnsupportedDtype { .. }),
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
    Err(CanddingError::UnsupportedOnDevice { .. })
  ));
  let bf16 =
    reject_unsupported_rerank_dtype("BAAI/bge-reranker-base", DType::BF16, rows, &Device::Cpu);
  assert!(matches!(
    bf16,
    Err(CanddingError::UnsupportedOnDevice { .. })
  ));
}

/// A descriptor whose three conventions all differ from the value a hardcoded default would supply: the head is
/// not `BertPooler`, the activation not `Identity` and the variant not `None`, so replacing any one field with a
/// constant, or dropping the variant, fails its own assertion.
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
    }
  );
}

/// The logit-score head's token ids are part of the head the mapping copies, not a default it supplies: two
/// descriptors that differ only in their ids map onto two different heads, each carrying its own.
#[test]
fn conventions_from_descriptor_carries_the_logit_score_ids() {
  let registered =
    registry::rerank::lookup("cross-encoder/ms-marco-MiniLM-L6-v2").expect("registered");
  for (true_token_id, false_token_id) in [(9693, 2152), (2152, 9693), (7, 11)] {
    let head = RerankHead::LogitScore {
      true_token_id,
      false_token_id,
    };
    let descriptor = RerankDescriptor {
      head,
      ..registered.clone()
    };
    assert_eq!(conventions_from_descriptor(&descriptor).head, head);
  }
}
