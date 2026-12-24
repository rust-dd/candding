use candle_core::DType;

use crate::models::SparseHead;
use crate::registry::DtypeSupport;
use crate::registry::Family;
use crate::registry::Support;
use crate::registry::WeightsFormat;
use crate::registry::sparse::entry::SparseComputation;
use crate::registry::sparse::entry::SparseEntry;

/// The token classifier shares the dense checkpoint. CPU F16 reaches a max-abs error of 0.07955
/// against the sparse ceiling of 0.005.
pub(super) const GTE_MULTILINGUAL: SparseEntry = SparseEntry {
  id: "Alibaba-NLP/gte-multilingual-base",
  family: Some(Family::GteNew),
  head: SparseHead::GteTokenClassification,
  vocab_size: 250048,
  default_max_length: 8192,
  cpu: Support::Verified,
  metal: Support::Verified,
  cuda: Support::Untested,
  dtypes: DtypeSupport::verified(),
  license: "Apache-2.0",
  size_gb: 0.61,
  phase: 6,
  weights: WeightsFormat::Safetensors,
  gated: false,
  accel_only_dtypes: &[DType::F16],
  head_source: None,
  head_revision: None,
  computation: SparseComputation::Encoded,
  cell_exceptions: &[],
};
