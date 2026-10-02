use candle_core::DType;

use crate::models::SparseHead;
use crate::registry::DtypeSupport;
use crate::registry::Family;
use crate::registry::Support;
use crate::registry::WeightsFormat;
use crate::registry::sparse::entry::SparseComputation;
use crate::registry::sparse::entry::SparseEntry;

/// `BAAI/bge-m3`'s second entry: `sparse_linear.pt`, a relu'd `Linear(1024, 1)` per token, over the dense entry's
/// encoder. The reference tokenizes with the published `tokenizer.json`, which a live FlagEmbedding call can differ
/// from by one trailing token; F16 misses its ceiling on the CPU, so it is accelerator-only.
pub(super) const BGE_M3_SPARSE: SparseEntry = SparseEntry {
  id: "BAAI/bge-m3",
  family: Some(Family::XlmRoberta),
  head: SparseHead::M3Linear,
  vocab_size: 250002,
  default_max_length: 8192,
  cpu: Support::Verified,
  metal: Support::Verified,
  cuda: Support::Untested,
  dtypes: DtypeSupport {
    f32: Support::Verified,
    f16: Support::Verified,
    bf16: Support::Verified,
  },
  license: "MIT",
  size_gb: 2.27,
  phase: 3,
  weights: WeightsFormat::Pickle,
  gated: false,
  accel_only_dtypes: &[DType::F16],
  head_source: None,
  head_revision: None,
  computation: SparseComputation::Encoded,
  cell_exceptions: &[],
};
