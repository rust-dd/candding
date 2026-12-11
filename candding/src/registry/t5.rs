use candle_core::DType;

use super::DtypeSupport;
use super::Family;
use super::Support;
use super::WeightsFormat;
use super::entry::Entry;
use crate::pooling::Pooling;

const fn t5(id: &'static str, default_max_length: usize) -> Entry {
  Entry {
    id,
    family: Family::T5,
    dim: 768,
    default_max_length,
    pooling: Pooling::Mean,
    cpu: Support::Verified,
    metal: Support::Verified,
    cuda: Support::Untested,
    query_template: None,
    passage_template: None,
    default_instruction: None,
    dense_dirs: &["2_Dense"],
    mrl: false,
    layer_norm_after_pooling: false,
    gated: false,
    default_dtype: DType::F32,
    dtypes: DtypeSupport::verified(),
    license: "Apache-2.0",
    size_gb: 0.222,
    phase: 6,
    weights: WeightsFormat::Safetensors,
    accel_only_dtypes: &[],
    cell_exceptions: &[],
  }
}

pub(super) const ENTRIES: &[Entry] = &[
  t5("sentence-transformers/sentence-t5-base", 256),
  t5("sentence-transformers/gtr-t5-base", 512),
];
