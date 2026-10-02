use crate::models::SparseHead;
use crate::registry::DtypeSupport;
use crate::registry::Family;
use crate::registry::Support;
use crate::registry::WeightsFormat;
use crate::registry::sparse::entry::SparseComputation;
use crate::registry::sparse::entry::SparseEntry;
use crate::registry::t4::T4_BF16_UNTESTED;

/// `Bm42` over `sentence-transformers/all-MiniLM-L6-v2`'s own weights: its reference repository,
/// `Qdrant/all_miniLM_L6_v2_with_attentions`, publishes only an ONNX export, so nothing is fetched from it, and its
/// English stopword list is compiled into the crate.
pub(super) const BM42: SparseEntry = SparseEntry {
  id: "sentence-transformers/all-MiniLM-L6-v2",
  family: Some(Family::Bert),
  head: SparseHead::Bm42,
  vocab_size: 30522,
  default_max_length: 256,
  cpu: Support::Verified,
  metal: Support::Verified,
  cuda: Support::Verified,
  dtypes: DtypeSupport::verified(),
  license: "Apache-2.0",
  size_gb: 0.09,
  phase: 3,
  weights: WeightsFormat::Safetensors,
  gated: false,
  accel_only_dtypes: &[],
  head_source: None,
  head_revision: None,
  computation: SparseComputation::Encoded,
  cell_exceptions: T4_BF16_UNTESTED,
};
