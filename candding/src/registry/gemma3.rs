use candle_core::DType;

use super::DtypeSupport;
use super::Family;
use super::Support;
use super::WeightsFormat;
use super::entry::Entry;
use crate::pooling::Pooling;

/// The sentence-transformers prompts: `search result` is the retrieval query task; the other task names
/// (`clustering`, `classification`, `sentence similarity`, `code retrieval`, `question answering`, `fact checking`,
/// `summarization`) go through `query_embed_with_instruction`.
const QUERY: &str = "task: {instruction} | query: {text}";
const INSTRUCTION: &str = "search result";
const PASSAGE: &str = "title: none | text: {text}";

/// F32 matches the sentence-transformers reference on CPU and on Metal, BF16 on Metal (candle has no CPU BF16 matmul). F16 is refused: the residual stream of
/// this model reaches about 60 000 by the twenty-third layer, and the last one carries it past the 65 504 an f16 can
/// hold, so the vectors come out NaN. transformers 5.16.1 in float16 produces the same NaN with peaks within 0.3 %
/// of candding's, so the limit belongs to the model, not to this implementation.
pub(super) const ENTRIES: &[Entry] = &[Entry {
  id: "google/embeddinggemma-300m",
  family: Family::Gemma3,
  dim: 768,
  default_max_length: 2048,
  pooling: Pooling::Mean,
  cpu: Support::Verified,
  metal: Support::Verified,
  cuda: Support::Untested,
  query_template: Some(QUERY),
  passage_template: Some(PASSAGE),
  default_instruction: Some(INSTRUCTION),
  dense_dirs: &["2_Dense", "3_Dense"],
  mrl: true,
  layer_norm_after_pooling: false,
  gated: true,
  default_dtype: DType::F32,
  dtypes: DtypeSupport {
    f32: Support::Verified,
    f16: Support::Unsupported,
    bf16: Support::Verified,
  },
  license: "gemma",
  size_gb: 1.2,
  phase: 1,
  weights: WeightsFormat::Safetensors,
  accel_only_dtypes: &[],
  cell_exceptions: &[],
}];
