use candle_core::DType;

use super::DtypeSupport;
use super::Family;
use super::Support;
use super::WeightsFormat;
use super::entry::Entry;
use crate::Pooling;
use crate::models::xlm_roberta_flash::DEFAULT_MAX_LENGTH;

pub(super) const ENTRIES: &[Entry] = &[Entry {
  id: "jinaai/jina-embeddings-v3",
  family: Family::XlmRobertaFlash,
  dim: 1024,
  default_max_length: DEFAULT_MAX_LENGTH,
  pooling: Pooling::Mean,
  cpu: Support::Verified,
  metal: Support::Verified,
  cuda: Support::Untested,
  query_template: Some("Represent the query for retrieving evidence documents: {text}"),
  passage_template: Some("Represent the document for retrieval: {text}"),
  default_instruction: None,
  dense_dirs: &[],
  mrl: true,
  layer_norm_after_pooling: false,
  gated: false,
  default_dtype: DType::F32,
  dtypes: DtypeSupport::verified(),
  license: "CC-BY-NC-4.0",
  size_gb: 1.145,
  phase: 6,
  weights: WeightsFormat::Safetensors,
  accel_only_dtypes: &[],
  cell_exceptions: &[],
}];
