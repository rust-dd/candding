use candle_core::DType;
use candle_core::Device;

use super::*;
use crate::embed::synthetic;
use crate::embed::synthetic::HIDDEN;
use crate::models::MultiVectorHead;
use crate::multi_vector::MaskedRowFill;
use crate::multi_vector::ScoreReduction;
use crate::registry::BackendSupport;
use crate::registry::DtypeBackendSupport;
use crate::registry::Family;
use crate::registry::WeightsFormat;

/// Reads the private field directly: this builder's own `batch_size` has no public getter (only the
/// consuming setter every builder field shares), and `default_batch_size_is_eight`'s own doc in `embed::
/// multi_vector::tests` used to check this too, before `MultiVectorTextEmbeddingBuilder` moved into its own
/// module and stopped being a private-field sibling of that test.
#[test]
fn default_batch_size_is_eight() {
  let builder = MultiVectorTextEmbeddingBuilder::new("org/unregistered");
  assert_eq!(builder.batch_size, 8);
}

/// A `StanfordColbert` head over the synthetic BERT, with `tiny_tokenizer_markers.json`'s own markers and mask.
fn stanford_descriptor() -> MultiVectorDescriptor {
  MultiVectorDescriptor {
    id: "synthetic/zero-colbert".to_string(),
    family: Family::Bert,
    head: MultiVectorHead::StanfordColbert,
    default_max_length: 32,
    keeps_cls_row: true,
    projection_in: HIDDEN,
    projection_out: 2,
    projection_bias: false,
    normalize: true,
    score_reduction: ScoreReduction::Sum,
    query_marker: Some("[unused0] ".to_string()),
    document_marker: Some("[unused1] ".to_string()),
    query_length: Some(8),
    attends_to_mask_tokens: false,
    masked_document_row_fill: MaskedRowFill::DtypeMinimum,
    position_scheme: None,
    backends: BackendSupport::untested(),
    dtype_backends: DtypeBackendSupport::untested(),
    license: "unknown".to_string(),
    size_gb: 0.0,
    phase: u8::MAX,
    weights: WeightsFormat::Safetensors,
    gated: false,
  }
}

/// `build` loads the weights in the dtype it resolves, read back from the loaded token embedding table: F32 when
/// the caller names none and F16 when the caller names it, on a zero-layer BERT with a `StanfordColbert` head.
#[test]
fn build_loads_the_weights_in_the_dtype_it_resolves() {
  let mut tensors = synthetic::zero_bert("", 19);
  tensors.insert("linear.weight".to_string(), synthetic::zeros(&[2, HIDDEN]));
  let config = synthetic::bert_config(19);
  let dir = synthetic::checkpoint(&config, "tiny_tokenizer_markers.json", &tensors);
  for (requested, expected) in [(None, DType::F32), (Some(DType::F16), DType::F16)] {
    let mut builder = MultiVectorTextEmbeddingBuilder::new(dir.path().to_str().unwrap())
      .descriptor(stanford_descriptor())
      .device(Device::Cpu);
    if let Some(dtype) = requested {
      builder = builder.dtype(dtype);
    }
    let model = builder.build().unwrap();
    assert_eq!(model.dtype(), expected, "requested {requested:?}");
    assert_eq!(model.weights_dtype(), expected, "requested {requested:?}");
  }
}
