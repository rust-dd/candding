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
    layer_norm_after_pooling: false,
    gated: false,
    default_dtype: DType::F32,
    dtypes: DtypeSupport::verified(),
    license: "MIT",
    size_gb,
    phase: 2,
    weights: WeightsFormat::Safetensors,
    accel_only_dtypes: &[],
  }
}

/// `size_gb` is the decimal-gigabyte download size of `model.safetensors`: 1 112 201 288 and 2 239 611 368 bytes.
pub(super) const ENTRIES: &[Entry] = &[
  e5("intfloat/multilingual-e5-base", 768, 1.11),
  e5("intfloat/multilingual-e5-large", 1024, 2.24),
  BGE_M3,
  PARAPHRASE_MULTILINGUAL_MPNET,
];

/// `BAAI/bge-m3` publishes no safetensors: its encoder weights are the 2 271 145 830-byte `pytorch_model.bin`,
/// which is what `WeightsFormat::Pickle` and the extra include pattern are for. Its card states that the model no
/// longer requires instructions on queries, and its `config_sentence_transformers.json` carries no `prompts` key,
/// so both templates are `None`. Two more heads sit beside the encoder as separate top-level files and are not
/// part of this entry: `sparse_linear.pt` (3 516 bytes, `Linear(1024, 1)` whose relu'd per-token output
/// FlagEmbedding scatters into the 250002-wide vocabulary by input token id with an `amax` reduce) loads through
/// a second catalog entry, `registry::sparse`'s own row for this id, rather than this dense one; and
/// `colbert_linear.pt` (2 100 674 bytes, `Linear(1024, 1024)` with bias, applied to positions after the CLS, the
/// classification row itself dropped) loads through a third, `registry::multi_vector`'s own row for this id.
/// Both `sparse_linear.pt` and `colbert_linear.pt` are in the pickle include patterns as of Phase 4a Part 2; a
/// fetch of this repository brings both side heads' files, not only the encoder's. Verified on 2026-09-11: F32
/// and F16 against the reference on CPU and on Metal, BF16 on Metal, and parity across the two backends; the 2.27
/// GB torch pickle loads in about 1.8 seconds.
const BGE_M3: Entry = Entry {
  id: "BAAI/bge-m3",
  family: Family::XlmRoberta,
  dim: 1024,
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
  license: "MIT",
  size_gb: 2.27,
  phase: 2,
  weights: WeightsFormat::Pickle,
  accel_only_dtypes: &[],
};

/// `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` is an `XLMRobertaModel` by its own `config.json`
/// (`"model_type": "xlm-roberta"`, `"architectures": ["XLMRobertaModel"]`, `type_vocab_size` 1,
/// `position_embedding_type` `"absolute"`, `layer_norm_eps` 1e-5, `max_position_embeddings` 514,
/// `pad_token_id` 1, `vocab_size` 250002) despite the `mpnet` in its name; the repository's own files say nothing
/// about why it is called that, and the architecture is what candding goes by. Its `modules.json` is `[Transformer,
/// Pooling]` with **no
/// `Normalize` module**, while `Entry::descriptor()` hardcodes `normalize: true`; the reference is generated with
/// the descriptor's own value, so the golden run measures what candding produces, and the observable difference
/// against a bare `SentenceTransformer.encode()` of this repository is the magnitude and never the direction. Its
/// `default_max_length` of 128 is the repository's own `sentence_bert_config.json` value, tied with
/// `paraphrase-multilingual-MiniLM-L12-v2` for the shortest default
/// in the catalog. `size_gb` is the decimal-gigabyte download size of `model.safetensors`, 1 112 201 288 bytes.
/// Verified on 2026-09-11: F32 and F16 against the reference on CPU and on Metal, BF16 on Metal, and parity across
/// the two backends.
const PARAPHRASE_MULTILINGUAL_MPNET: Entry = Entry {
  id: "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
  family: Family::XlmRoberta,
  dim: 768,
  default_max_length: 128,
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
  size_gb: 1.11,
  phase: 2,
  weights: WeightsFormat::Safetensors,
  accel_only_dtypes: &[],
};
