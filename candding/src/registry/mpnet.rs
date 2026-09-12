use candle_core::DType;

use super::DtypeSupport;
use super::Family;
use super::Support;
use super::WeightsFormat;
use super::entry::Entry;
use crate::pooling::Pooling;

/// `sentence-transformers/all-mpnet-base-v2` is the catalog's only genuine MPNet: `"model_type": "mpnet"`,
/// `"architectures": ["MPNetForMaskedLM"]`, and no masked-language head anywhere in the 200-tensor safetensors
/// file, so the architecture string names the training recipe rather than what ships. Its `modules.json` is
/// `[Transformer, Pooling, Normalize]` with mean pooling over a `word_embedding_dimension` of 768, it ships no
/// `Dense` directory, its `config_sentence_transformers.json` has no `prompts` key and its card names no prefix,
/// so both templates and the instruction are `None` and `mrl` is false. `default_max_length` is 384, the
/// `max_seq_length` its own `sentence_bert_config.json` publishes, while the position table holds 512; the card
/// states the same truncation in words. `size_gb` is the decimal-gigabyte download size of `model.safetensors`,
/// 437 971 872 bytes. Verified on 2026-09-11: F32 and F16 against the reference on CPU and on Metal, BF16 on Metal,
/// and parity across the two backends.
pub(super) const ENTRIES: &[Entry] = &[Entry {
  id: "sentence-transformers/all-mpnet-base-v2",
  family: Family::Mpnet,
  dim: 768,
  default_max_length: 384,
  pooling: Pooling::Mean,
  cpu: Support::Verified,
  metal: Support::Verified,
  cuda: Support::Untested,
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
}];
