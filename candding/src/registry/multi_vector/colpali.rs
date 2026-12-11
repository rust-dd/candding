use candle_core::DType;

use crate::models::MultiVectorHead;
use crate::multi_vector::MaskedRowFill;
use crate::multi_vector::ScoreReduction;
use crate::registry::DtypeSupport;
use crate::registry::Family;
use crate::registry::Support;
use crate::registry::WeightsFormat;
use crate::registry::multi_vector::entry::MultiVectorEntry;

pub(super) const COLPALI: MultiVectorEntry = MultiVectorEntry {
  id: "vidore/colpali-v1.3-merged",
  family: Family::ColPali,
  head: MultiVectorHead::ColPali,
  default_dtype: DType::F16,
  default_max_length: 8192,
  keeps_cls_row: true,
  projection_in: 2048,
  projection_out: 128,
  projection_bias: true,
  normalize: true,
  score_reduction: ScoreReduction::Sum,
  query_marker: Some("<bos>Query: "),
  document_marker: None,
  query_length: None,
  attends_to_mask_tokens: true,
  masked_document_row_fill: MaskedRowFill::Zero,
  position_scheme: None,
  cpu: Support::Verified,
  metal: Support::Untested,
  cuda: Support::Untested,
  dtypes: DtypeSupport {
    f32: Support::Untested,
    f16: Support::Verified,
    bf16: Support::Untested,
  },
  license: "gemma",
  size_gb: 5.849,
  phase: 6,
  weights: WeightsFormat::Safetensors,
  gated: false,
  // F32 CPU page vectors exceed the per-component golden threshold on both standard and Accelerate GEMM.
  accel_only_dtypes: &[DType::F32],
  cell_exceptions: &[],
};
