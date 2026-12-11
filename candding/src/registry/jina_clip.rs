use candle_core::DType;

use super::DtypeSupport;
use super::Family;
use super::Support;
use super::WeightsFormat;
use super::entry::Entry;
use crate::pooling::Pooling;

pub(super) const ENTRIES: &[Entry] = &[Entry {
  id: "jinaai/jina-clip-v1",
  family: Family::JinaClip,
  dim: 768,
  default_max_length: 512,
  pooling: Pooling::Mean,
  cpu: Support::Verified,
  metal: Support::Untested,
  cuda: Support::Untested,
  query_template: None,
  passage_template: None,
  default_instruction: None,
  dense_dirs: &[],
  mrl: false,
  layer_norm_after_pooling: false,
  gated: false,
  default_dtype: DType::F32,
  dtypes: DtypeSupport {
    f32: Support::Verified,
    f16: Support::Verified,
    bf16: Support::Untested,
  },
  license: "Apache-2.0",
  size_gb: 0.891,
  phase: 6,
  weights: WeightsFormat::Safetensors,
  accel_only_dtypes: &[],
  cell_exceptions: &[],
}];
