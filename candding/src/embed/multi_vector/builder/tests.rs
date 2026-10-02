use candle_core::DType;
use candle_core::Device;
use candle_core::Tensor;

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

/// Every hidden state of this zero-layer BERT is its LayerNorm bias, `[3, 4, 0, 0]`, and the projection keeps the first
/// two components, so every row is `[3, 4]`: unit length unless `normalize(false)` asks for it raw.
#[test]
fn rows_are_unit_length_unless_normalize_is_turned_off() {
  let mut tensors = synthetic::zero_bert("", 19);
  let bias = Tensor::new(&[3f32, 4.0, 0.0, 0.0], &Device::Cpu).unwrap();
  tensors.insert("embeddings.LayerNorm.bias".to_string(), bias);
  let keep_two = Tensor::new(&[[1f32, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], &Device::Cpu).unwrap();
  tensors.insert("linear.weight".to_string(), keep_two);
  let config = synthetic::bert_config(19);
  let dir = synthetic::checkpoint(&config, "tiny_tokenizer_markers.json", &tensors);
  for (normalize, expected) in [(None, [0.6, 0.8]), (Some(false), [3.0, 4.0])] {
    let mut builder = MultiVectorTextEmbeddingBuilder::new(dir.path().to_str().unwrap())
      .descriptor(stanford_descriptor())
      .device(Device::Cpu);
    if let Some(normalize) = normalize {
      builder = builder.normalize(normalize);
    }
    let embedding = builder
      .build()
      .unwrap()
      .passage_embed(&["a b"], None)
      .unwrap()
      .remove(0);
    assert!(embedding.row_count() > 0);
    for row in embedding.rows() {
      let close = row.iter().zip(expected).all(|(a, e)| (a - e).abs() < 1e-6);
      assert!(close, "{normalize:?}: {row:?} against {expected:?}");
    }
  }
}
