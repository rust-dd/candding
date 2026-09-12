use candle_core::DType;

use super::DtypeSupport;
use super::Family;
use super::Support;
use super::WeightsFormat;
use super::entry::Entry;
use crate::pooling::Pooling;

const NOMIC_QUERY: &str = "search_query: {text}";
const NOMIC_PASSAGE: &str = "search_document: {text}";
const SNOWFLAKE_QUERY: &str = "Represent this sentence for searching relevant passages: {text}";

/// Every one of the three shares all of this: `"model_type": "nomic_bert"`, 112 tensors with no bias on any
/// projection, no position table and no pooler, a 768-wide, 12-layer, 12-head encoder, `default_max_length` 8192
/// from each repository's own `sentence_bert_config.json`, no `Dense` directory, Apache-2.0 and not gated, F32 on
/// disk and as `default_dtype`, and `weights: Safetensors`. `size_gb` is 0.55 from a shared `model.safetensors` of
/// 546 938 168 bytes on all three. `cpu`, `metal` and `dtypes` are `Pending`, the three ids
/// `registry/tests/mod.rs`'s `PENDING_ALLOWED` names; `cuda` is `Untested` like every other catalog entry.
const fn nomic(
  id: &'static str,
  pooling: Pooling,
  query_template: Option<&'static str>,
  passage_template: Option<&'static str>,
  mrl: bool,
  layer_norm_after_pooling: bool,
) -> Entry {
  Entry {
    id,
    family: Family::NomicBert,
    dim: 768,
    default_max_length: 8192,
    pooling,
    cpu: Support::Pending,
    metal: Support::Pending,
    cuda: Support::Untested,
    query_template,
    passage_template,
    default_instruction: None,
    dense_dirs: &[],
    mrl,
    layer_norm_after_pooling,
    gated: false,
    default_dtype: DType::F32,
    dtypes: DtypeSupport::pending(),
    license: "Apache-2.0",
    size_gb: 0.55,
    phase: 2,
    weights: WeightsFormat::Safetensors,
    accel_only_dtypes: &[],
  }
}

/// `modules.json` is `[Transformer, Pooling, Normalize]`: mean pooling, and the query and passage prefixes come
/// from the model card rather than from `config_sentence_transformers.json`. `config.json` sets
/// `rotary_scaling_factor: 2` with no `max_trained_positions` of its own, so the dynamic-NTK base rescales past
/// this family's shared default of 2048 trained positions; its own `max_position_embeddings` is 8192, the same
/// figure `default_max_length` above carries independently from `sentence_bert_config.json`.
const V1: Entry = nomic(
  "nomic-ai/nomic-embed-text-v1",
  Pooling::Mean,
  Some(NOMIC_QUERY),
  Some(NOMIC_PASSAGE),
  false,
  false,
);

/// `modules.json` is `[Transformer, Pooling]`, with no `Normalize` module; `Entry::descriptor()` still says
/// `normalize: true`, as it does for every catalog entry. The only entry with `mrl: true` and
/// `layer_norm_after_pooling: true`: the model card's own `encode` applies a LayerNorm with no affine parameters
/// to the pooled vector before the Matryoshka slice, both steps this family's config alone cannot express.
/// `config.json` sets `rotary_scaling_factor: null` with `max_trained_positions: 2048` and its own
/// `max_position_embeddings: 2048`; the reference runs it unscaled at every length up to 8192 rather than
/// applying the dynamic-NTK rescaling `v1` and the Snowflake checkpoint use past their own trained length.
const V1_5: Entry = nomic(
  "nomic-ai/nomic-embed-text-v1.5",
  Pooling::Mean,
  Some(NOMIC_QUERY),
  Some(NOMIC_PASSAGE),
  true,
  true,
);

/// `modules.json` is `[Transformer, Pooling, Normalize]`: CLS pooling, and the query prefix comes from
/// `config_sentence_transformers.json`'s own prompt entry rather than the model card the other two publish theirs
/// on. No passage prefix at all. `config.json` sets `rotary_scaling_factor: 2` with `max_trained_positions: 2048`
/// and no `max_position_embeddings` of its own, the same dynamic-NTK shape `v1` uses.
const SNOWFLAKE_ARCTIC_EMBED_M_LONG: Entry = nomic(
  "Snowflake/snowflake-arctic-embed-m-long",
  Pooling::Cls,
  Some(SNOWFLAKE_QUERY),
  None,
  false,
  false,
);

pub(super) const ENTRIES: &[Entry] = &[V1, V1_5, SNOWFLAKE_ARCTIC_EMBED_M_LONG];
