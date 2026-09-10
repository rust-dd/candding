use candle_core::DType;

use super::DtypeSupport;
use super::Family;
use super::Support;
use super::WeightsFormat;
use super::entry::Entry;
use crate::pooling::Pooling;

/// Neither e5 repository ships a `config_sentence_transformers.json`; the prefixes come from the model card, which
/// states them twice and gives `query: ` as the right prefix for symmetric tasks as well. There is no instruction
/// placeholder, so `default_instruction` stays `None`.
const QUERY: &str = "query: {text}";
const PASSAGE: &str = "passage: {text}";

/// Verified on 2026-09-11: F32 matches the sentence-transformers reference on CPU and on Metal, F16 on both, BF16 on
/// Metal, which is every run candle can make of them. CUDA has not been run.
const fn e5(id: &'static str, dim: usize, size_gb: f32) -> Entry {
  Entry {
    id,
    family: Family::XlmRoberta,
    dim,
    default_max_length: 512,
    pooling: Pooling::Mean,
    cpu: Support::Verified,
    metal: Support::Verified,
    cuda: Support::Untested,
    query_template: Some(QUERY),
    passage_template: Some(PASSAGE),
    default_instruction: None,
    dense_dirs: &[],
    mrl: false,
    gated: false,
    default_dtype: DType::F32,
    dtypes: DtypeSupport::verified(),
    license: "MIT",
    size_gb,
    phase: 2,
    weights: WeightsFormat::Safetensors,
  }
}

/// `size_gb` is the decimal-gigabyte download size of `model.safetensors`: 1 112 201 288 and 2 239 611 368 bytes.
pub(super) const ENTRIES: &[Entry] = &[
  e5("intfloat/multilingual-e5-base", 768, 1.11),
  e5("intfloat/multilingual-e5-large", 1024, 2.24),
];
