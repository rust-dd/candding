use candle_core::DType;

use super::DtypeSupport;
use super::Family;
use super::Support;
use super::WeightsFormat;
use super::entry::Entry;
use super::t4::T4_BF16_UNTESTED;
use crate::pooling::Pooling;

const NOMIC_QUERY: &str = "search_query: {text}";
const NOMIC_PASSAGE: &str = "search_document: {text}";
const SNOWFLAKE_QUERY: &str = "Represent this sentence for searching relevant passages: {text}";

/// Every one of the three shares all of this: `"model_type": "nomic_bert"`, 112 tensors with no bias on any
/// projection, no position table and no pooler, a 768-wide, 12-layer, 12-head encoder, `default_max_length` 8192
/// from each repository's own `sentence_bert_config.json`, no `Dense` directory, Apache-2.0 and not gated, F32 on
/// disk and as `default_dtype`, and `weights: Safetensors`. `size_gb` is 0.55 from a shared `model.safetensors` of
/// 546 938 168 bytes on all three. `cuda` is `Untested` here and `V1_5` overrides it with its T4 run; none of the three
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
    cell_exceptions: &[],
  }
}

/// `nomic-ai/nomic-embed-text-v1`: mean pooling, the model card's `search_query: ` and `search_document: ` prefixes,
/// and dynamic NTK rescaling past 2048 trained positions, with `rotary_scaling_factor: 2`.
const V1: Entry = nomic(
  "nomic-ai/nomic-embed-text-v1",
  Pooling::Mean,
  Some(NOMIC_QUERY),
  Some(NOMIC_PASSAGE),
  false,
  false,
  Support::Verified,
);

/// `nomic-ai/nomic-embed-text-v1.5`: the one entry with `mrl` and `layer_norm_after_pooling`, from its model card's
/// `encode`; no `Normalize` module, and `rotary_scaling_factor: null`, so its base never rescales.
const V1_5: Entry = Entry {
  cuda: Support::Verified,
  cell_exceptions: T4_BF16_UNTESTED,
  ..nomic(
    "nomic-ai/nomic-embed-text-v1.5",
    Pooling::Mean,
    Some(NOMIC_QUERY),
    Some(NOMIC_PASSAGE),
    true,
    true,
    Support::Verified,
  )
};

/// `Snowflake/snowflake-arctic-embed-m-long`: CLS pooling, a query prompt from `config_sentence_transformers.json`,
/// and `v1`'s dynamic NTK; its modelling code lives in its own repository, so `code_revision` equals `commit`.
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
