use candle_core::DType;

use super::DtypeSupport;
use super::Family;
use super::Support;
use super::entry::Entry;
use crate::pooling::Pooling;

/// The sentence-transformers prompts: `search result` is the retrieval query task; the other task names
/// (`clustering`, `classification`, `sentence similarity`, `code retrieval`, `question answering`, `fact checking`,
/// `summarization`) go through `query_embed_with_instruction`.
const QUERY: &str = "task: {instruction} | query: {text}";
const INSTRUCTION: &str = "search result";
const PASSAGE: &str = "title: none | text: {text}";

/// Statuses start `Untested` and flip to `Verified` in the commit that lands the golden and parity runs.
pub(super) const ENTRIES: &[Entry] = &[Entry {
  id: "google/embeddinggemma-300m",
  family: Family::Gemma3,
  dim: 768,
  default_max_length: 2048,
  pooling: Pooling::Mean,
  cpu: Support::Untested,
  metal: Support::Untested,
  cuda: Support::Untested,
  query_template: Some(QUERY),
  passage_template: Some(PASSAGE),
  default_instruction: Some(INSTRUCTION),
  dense_dirs: &["2_Dense", "3_Dense"],
  mrl: true,
  gated: true,
  default_dtype: DType::F32,
  dtypes: DtypeSupport::untested(),
  license: "gemma",
  size_gb: 1.2,
  phase: 1,
}];
