use candle_core::DType;

use super::DtypeSupport;
use super::Family;
use super::Support;
use super::WeightsFormat;
use super::entry::Entry;
use crate::pooling::Pooling;

/// Both declare `"model_type": "new"`, the bare English word `NewConfig.model_type` hardcodes, and share
/// `dim` 768, `default_max_length` 8192 from each repository's own `sentence_bert_config.json`, `Pooling::Cls`, no
/// templates and no instruction, empty `dense_dirs`, `layer_norm_after_pooling: false`, Apache-2.0 and not gated,
/// F32 as `default_dtype`, phase 2, `WeightsFormat::Safetensors` and no `accel_only_dtypes`. Both pin their
/// modelling code to `Alibaba-NLP/new-impl` by `auto_map`, so the reference for either is `just golden-remote <id>
/// NewModel 40ced75c3017eb27626c9d4ea981bde21a2662f4` — that third repository's own sha, shared by both entries
/// rather than either model's own snapshot, the `nomic-bert-2048` arrangement rather than the Snowflake one. `cpu`
/// and `metal` are `Support::Verified`, `cuda` stays `Untested` like every other catalog entry, and `dtypes` is
/// `DtypeSupport::verified()`: both entries' own doc comments below name exactly the runs that proved it.
const fn gte_new(id: &'static str, mrl: bool, size_gb: f32) -> Entry {
  Entry {
    id,
    family: Family::GteNew,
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
    mrl,
    layer_norm_after_pooling: false,
    gated: false,
    default_dtype: DType::F32,
    dtypes: DtypeSupport::verified(),
    license: "Apache-2.0",
    size_gb,
    phase: 2,
    weights: WeightsFormat::Safetensors,
    accel_only_dtypes: &[],
  }
}

/// `modules.json` is `[Transformer, Pooling, Normalize]`, so its raw pooled output is already unit length before
/// candding's own normalization runs. Its 138-tensor safetensors header carries a `new.` prefix on 136 of them —
/// `NewPreTrainedModel.base_model_prefix` showing through because the published checkpoint is a
/// `NewForTokenClassification` wrapper around the backbone — and no prefix on the other two, `classifier.weight
/// [1, 768]` and `classifier.bias [1]`, that same wrapper's own token-classification head. It also carries a
/// one-row `new.embeddings.token_type_embeddings.weight` (`type_vocab_size: 1`) that every position reads.
/// `rope_theta` is 20000 with `rope_scaling {factor: 8.0, type: "ntk"}`. `size_gb` is 0.61, from
/// `model.safetensors` at 610 753 338 bytes. The card's own Matryoshka comment — "should be in [128, 768]" — is
/// the only file in the repository or its reference code that names an elastic dimension for this checkpoint;
/// nothing in en-v1.5's own files makes the same claim.
/// Verified on 2026-09-15: F32 and F16 against the fp32 sentence-transformers reference on CPU and on Metal, BF16
/// on Metal, which is every run candle can make of it, and parity against CPU at cosine >= 0.999.
const MULTILINGUAL_BASE: Entry = gte_new("Alibaba-NLP/gte-multilingual-base", true, 0.61);

/// `modules.json` is `[Transformer, Pooling]`, with no `Normalize` module, so its raw pooled output is not unit
/// length. Its 135-tensor safetensors header carries no prefix at all, and `type_vocab_size: 0` means it builds no
/// token-type table at all, not a table of size zero. `rope_theta` is 500000 with `rope_scaling {factor: 2.0,
/// type: "ntk"}`. `size_gb` is 0.55, from `model.safetensors` at 547 119 128 bytes.
/// Verified on 2026-09-15: F32 and F16 against the fp32 sentence-transformers reference on CPU and on Metal, BF16
/// on Metal, which is every run candle can make of it, and parity against CPU at cosine >= 0.999.
const BASE_EN_V1_5: Entry = gte_new("Alibaba-NLP/gte-base-en-v1.5", false, 0.55);

pub(super) const ENTRIES: &[Entry] = &[MULTILINGUAL_BASE, BASE_EN_V1_5];
