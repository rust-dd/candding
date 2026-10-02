use crate::models::MultiVectorHead;
use crate::multi_vector::MaskedRowFill;
use crate::multi_vector::ScoreReduction;
use crate::registry::DtypeSupport;
use crate::registry::Family;
use crate::registry::Support;
use crate::registry::WeightsFormat;
use crate::registry::multi_vector::entry::MultiVectorEntry;

/// `colbert-ir/colbertv2.0`: a bias-free `Linear(768, 128)` at the root of its `model.safetensors`, over a
/// `bert-base-uncased` encoder. Its metadata predates marker keys, so it takes the reference's fallback markers,
/// `[unused0] ` and `[unused1] `; documents are cut at 180 tokens and queries padded to 32 rows.
pub(super) const COLBERTV2_MULTI_VECTOR: MultiVectorEntry = MultiVectorEntry {
  id: "colbert-ir/colbertv2.0",
  family: Family::Bert,
  head: MultiVectorHead::StanfordColbert,
  default_max_length: 180,
  keeps_cls_row: true,
  projection_in: 768,
  projection_out: 128,
  projection_bias: false,
  normalize: true,
  score_reduction: ScoreReduction::Sum,
  query_marker: Some("[unused0] "),
  document_marker: Some("[unused1] "),
  query_length: Some(32),
  attends_to_mask_tokens: false,
  masked_document_row_fill: MaskedRowFill::DtypeMinimum,
  position_scheme: None,
  cpu: Support::Verified,
  metal: Support::Verified,
  cuda: Support::Untested,
  dtypes: DtypeSupport {
    f32: Support::Verified,
    f16: Support::Verified,
    bf16: Support::Verified,
  },
  license: "MIT",
  size_gb: 0.44,
  phase: 4,
  weights: WeightsFormat::Safetensors,
  gated: false,
  accel_only_dtypes: &[],
  cell_exceptions: &[],
};
