use candle_core::DType;

use super::DtypeSupport;
use super::Family;
use super::Support;
use super::WeightsFormat;
use super::entry::Entry;
use crate::pooling::Pooling;

/// `"model_type": "modernbert"` reaches this family with no discriminator needed. `modules.json` holds two
/// modules, Transformer and Pooling (`cls`); there is no `Normalize` module, no `prompts` entry in
/// `config_sentence_transformers.json`, and no `*_Dense` directory. Attention alternates every third layer,
/// layer 0 included, between a global rope theta of 160000 and a local one of 10000 inside a sliding window.
/// `config.json`'s `max_position_embeddings` is 8192; the repository ships no `sentence_bert_config.json`, so
/// sentence-transformers derives `max_seq_length` from that same figure. The checkpoint is F16 on disk,
/// 298 041 568 bytes, 0.30 GB.
/// Verified on 2026-09-15: F32 and F16 against the fp32 sentence-transformers reference on CPU and on Metal, BF16
/// on Metal, which is every run candle can make of it, and parity against CPU at cosine >= 0.999.
pub(super) const ENTRIES: &[Entry] = &[Entry {
  id: "Alibaba-NLP/gte-modernbert-base",
  family: Family::ModernBert,
  dim: 768,
  default_max_length: 8192,
  pooling: Pooling::Cls,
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
  size_gb: 0.30,
  phase: 2,
  weights: WeightsFormat::Safetensors,
  accel_only_dtypes: &[],
}];
