use candle_core::DType;

use super::DtypeSupport;
use super::Family;
use super::Support;
use super::WeightsFormat;
use super::entry::Entry;
use super::t4::T4_BF16_UNTESTED;
use crate::pooling::Pooling;

/// `sentence-transformers/all-mpnet-base-v2`, the catalog's one MPNet: mean pooling, no templates, and a default
/// length of 384 from its `sentence_bert_config.json`, below the position table's 512.
pub(super) const ENTRIES: &[Entry] = &[Entry {
  id: "sentence-transformers/all-mpnet-base-v2",
  family: Family::Mpnet,
  dim: 768,
  default_max_length: 384,
  pooling: Pooling::Mean,
  cpu: Support::Verified,
  metal: Support::Verified,
  cuda: Support::Verified,
  query_template: None,
  passage_template: None,
  default_instruction: None,
  dense_dirs: &[],
  mrl: false,
  layer_norm_after_pooling: false,
  gated: false,
  default_dtype: DType::F32,
  dtypes: DtypeSupport::verified(),
  license: "Apache-2.0",
  size_gb: 0.44,
  phase: 2,
  weights: WeightsFormat::Safetensors,
  accel_only_dtypes: &[],
  cell_exceptions: T4_BF16_UNTESTED,
}];
