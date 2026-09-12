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
/// 546 938 168 bytes on all three. `cuda` is `Untested` like every other catalog entry, and none of the three
/// needs its own `accel_only_dtypes`. `status` covers `cpu`, `metal` and all three of `dtypes` at once, because a checkpoint's
/// golden and parity runs flip every one of those together.
const fn nomic(
  id: &'static str,
  pooling: Pooling,
  query_template: Option<&'static str>,
  passage_template: Option<&'static str>,
  mrl: bool,
  layer_norm_after_pooling: bool,
  status: Support,
) -> Entry {
  Entry {
    id,
    family: Family::NomicBert,
    dim: 768,
    default_max_length: 8192,
    pooling,
    cpu: status,
    metal: status,
    cuda: Support::Untested,
    query_template,
    passage_template,
    default_instruction: None,
    dense_dirs: &[],
    mrl,
    layer_norm_after_pooling,
    gated: false,
    default_dtype: DType::F32,
    dtypes: match status {
      Support::Verified => DtypeSupport::verified(),
      _ => DtypeSupport::pending(),
    },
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
/// Verified on 2026-09-12: F32 and F16 against the fp32 sentence-transformers reference on CPU and on Metal, BF16
/// on Metal, which is every run candle can make of it, and parity against CPU at cosine >= 0.999.
const V1: Entry = nomic(
  "nomic-ai/nomic-embed-text-v1",
  Pooling::Mean,
  Some(NOMIC_QUERY),
  Some(NOMIC_PASSAGE),
  false,
  false,
  Support::Verified,
);

/// `modules.json` is `[Transformer, Pooling]`, with no `Normalize` module; `Entry::descriptor()` still says
/// `normalize: true`, as it does for every catalog entry. The only entry that sets both `mrl: true` and
/// `layer_norm_after_pooling: true`: the model card's own `encode` applies a LayerNorm with no affine parameters
/// to the pooled vector before the Matryoshka slice, both steps this family's config alone cannot express.
/// `config.json` sets `rotary_scaling_factor: null` with `max_trained_positions: 2048` and its own
/// `max_position_embeddings: 2048`; the reference runs it unscaled at every length up to 8192 rather than
/// applying the dynamic-NTK rescaling `v1` and the Snowflake checkpoint use past their own trained length.
/// Verified on 2026-09-12: F32 and F16 against the fp32 sentence-transformers reference on CPU and on Metal, BF16
/// on Metal, which is every run candle can make of it, and parity against CPU at cosine >= 0.999.
const V1_5: Entry = nomic(
  "nomic-ai/nomic-embed-text-v1.5",
  Pooling::Mean,
  Some(NOMIC_QUERY),
  Some(NOMIC_PASSAGE),
  true,
  true,
  Support::Verified,
);

/// `modules.json` is `[Transformer, Pooling, Normalize]`: CLS pooling, and the query prefix comes from
/// `config_sentence_transformers.json`'s own prompt entry rather than the model card the other two publish theirs
/// on. No passage prefix at all. `config.json` sets `rotary_scaling_factor: 2` with `max_trained_positions: 2048`
/// and no `max_position_embeddings` of its own, the same dynamic-NTK shape `v1` uses. Its modelling code lives in
/// the model repository itself rather than a separate one, so `meta.json`'s `code_revision` and `commit` are the
/// same string, `92d97331f1f4b6a366c1f161354b9f3390cc219f`, unlike `v1` and `v1.5`, whose code is pinned in
/// `nomic-ai/nomic-bert-2048`.
/// Verified on 2026-09-12: F32 and F16 against the fp32 sentence-transformers reference on CPU and on Metal, BF16
/// on Metal, which is every run candle can make of it, and parity against CPU at cosine >= 0.999. The dynamic-NTK
/// branch itself, past 2048 tokens, is verified separately: at 3026 tokens, embedded alone on CPU in F32, cosine
/// 1.000000 against a sentence-transformers reference run with the same rescaling (see the family page's rotary
/// section).
const SNOWFLAKE_ARCTIC_EMBED_M_LONG: Entry = nomic(
  "Snowflake/snowflake-arctic-embed-m-long",
  Pooling::Cls,
  Some(SNOWFLAKE_QUERY),
  None,
  false,
  false,
  Support::Verified,
);

pub(super) const ENTRIES: &[Entry] = &[V1, V1_5, SNOWFLAKE_ARCTIC_EMBED_M_LONG];
