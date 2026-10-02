//! Each descriptor's `new` against a full literal: the arguments land in their own fields, the rest in its defaults.

use std::borrow::Cow;

use candle_core::DType;

use crate::models::MultiVectorHead;
use crate::models::RerankHead;
use crate::models::SparseHead;
use crate::multi_vector::MaskedRowFill;
use crate::multi_vector::ScoreReduction;
use crate::pooling::Pooling;
use crate::registry::BackendSupport;
use crate::registry::DtypeBackendSupport;
use crate::registry::Family;
use crate::registry::ModelDescriptor;
use crate::registry::WeightsFormat;
use crate::registry::multi_vector::MultiVectorDescriptor;
use crate::registry::rerank::RerankDescriptor;
use crate::registry::rerank::RerankInput;
use crate::registry::sparse::SparseComputation;
use crate::registry::sparse::SparseDescriptor;
use crate::rerank::ScoreActivation;
use crate::tokenizer::PromptTemplate;

#[test]
fn a_new_model_descriptor_takes_the_snapshot_defaults() {
  let expected = ModelDescriptor {
    id: "org/dense".to_string(),
    family: Family::Bert,
    dim: 384,
    default_max_length: 512,
    pooling: Pooling::Cls,
    normalize: false,
    query_template: None,
    passage_template: None,
    default_instruction: None,
    dense_dirs: Vec::new(),
    mrl: false,
    layer_norm_after_pooling: false,
    license: "unknown".to_string(),
    size_gb: 0.0,
    gated: false,
    phase: u8::MAX,
    backends: BackendSupport::untested(),
    default_dtype: DType::F32,
    dtype_backends: DtypeBackendSupport::untested(),
  };
  let descriptor = ModelDescriptor::new("org/dense", Family::Bert, 384, Pooling::Cls);
  assert_eq!(descriptor, expected);
}

#[test]
fn a_new_sparse_descriptor_is_an_encoded_head_with_the_snapshot_defaults() {
  let expected = SparseDescriptor {
    id: "org/sparse".to_string(),
    family: Some(Family::Qwen3),
    head: SparseHead::SpladeTied,
    vocab_size: 151_936,
    default_max_length: 512,
    backends: BackendSupport::untested(),
    dtype_backends: DtypeBackendSupport::untested(),
    license: "unknown".to_string(),
    size_gb: 0.0,
    phase: u8::MAX,
    weights: WeightsFormat::Safetensors,
    gated: false,
    head_source: None,
    head_revision: None,
    computation: SparseComputation::Encoded,
  };
  let descriptor =
    SparseDescriptor::new("org/sparse", Family::Qwen3, SparseHead::SpladeTied, 151_936);
  assert_eq!(descriptor, expected);
}

/// The flags are not arguments, so two of them cannot trade places; they take the shape most registered checkpoints
/// state, rows normalized as everywhere in the crate.
#[test]
fn a_new_multi_vector_descriptor_keeps_each_row_fact_in_its_own_field() {
  let expected = MultiVectorDescriptor {
    id: "org/colbert".to_string(),
    family: Family::Bert,
    head: MultiVectorHead::StanfordColbert,
    default_max_length: 512,
    keeps_cls_row: true,
    projection_in: 768,
    projection_out: 128,
    projection_bias: false,
    normalize: true,
    score_reduction: ScoreReduction::Sum,
    query_marker: None,
    document_marker: None,
    query_length: None,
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
  };
  let head = MultiVectorHead::StanfordColbert;
  let descriptor = MultiVectorDescriptor::new("org/colbert", Family::Bert, head, 768, 128);
  assert_eq!(descriptor, expected);
}

#[test]
fn a_new_rerank_descriptor_takes_the_snapshot_defaults() {
  let input = RerankInput::Prompt {
    template: PromptTemplate::Qwen3Reranker,
    default_instruction: Cow::Borrowed("judge it"),
  };
  let expected = RerankDescriptor {
    id: "org/reranker".to_string(),
    family: Family::Qwen3,
    head: RerankHead::BertPooler,
    default_max_length: 512,
    score_activation: ScoreActivation::Sigmoid,
    input: input.clone(),
    alibi_variant: None,
    position_scheme: None,
    default_dtype: DType::F32,
    backends: BackendSupport::untested(),
    dtype_backends: DtypeBackendSupport::untested(),
    license: "unknown".to_string(),
    size_gb: 0.0,
    phase: u8::MAX,
    weights: WeightsFormat::Safetensors,
    gated: false,
  };
  let head = RerankHead::BertPooler;
  let descriptor = RerankDescriptor::new(
    "org/reranker",
    Family::Qwen3,
    head,
    ScoreActivation::Sigmoid,
    input,
  );
  assert_eq!(descriptor, expected);
}
