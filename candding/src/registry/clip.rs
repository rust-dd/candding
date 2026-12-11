use candle_core::DType;

use super::DtypeSupport;
use super::Family;
use super::Support;
use super::WeightsFormat;
use super::entry::Entry;
use crate::pooling::Pooling;

pub(super) const ENTRIES: &[Entry] = &[Entry {
  id: "openai/clip-vit-base-patch32",
  family: Family::Clip,
  dim: 512,
  default_max_length: 77,
  pooling: Pooling::Eos,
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
  license: "MIT",
  size_gb: 0.605,
  phase: 6,
  weights: WeightsFormat::Pickle,
  accel_only_dtypes: &[],
  cell_exceptions: &[],
}];
