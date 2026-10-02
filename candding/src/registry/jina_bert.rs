use candle_core::DType;

use super::DtypeSupport;
use super::Family;
use super::Support;
use super::WeightsFormat;
use super::entry::Entry;
use super::t4::T4_BF16_UNTESTED;
use crate::pooling::Pooling;

/// Every one of the six shares all of this: mean pooling over its own `1_Pooling/config.json`, a
/// `default_max_length` of 8192 from its own `sentence_bert_config.json`, no `Dense` directory, no `prompts` key
/// and no card-documented prefix, no Matryoshka, Apache-2.0 and not gated, and `default_dtype: DType::F32`
/// although every checkpoint is F16 on disk — including the two whose `config.json` declares
/// `"torch_dtype": "float32"`, which the byte counts disprove independently of the header. `size_gb` is the
/// decimal-gigabyte download size of `model.safetensors`.
const fn jina(
  id: &'static str,
  dim: usize,
  size_gb: f32,
  backends: Support,
  dtypes: DtypeSupport,
  accel_only_dtypes: &'static [DType],
) -> Entry {
  Entry {
    id,
    family: Family::JinaBert,
    dim,
    default_max_length: 8192,
    pooling: Pooling::Mean,
    cpu: backends,
    metal: backends,
    cuda: Support::Untested,
    query_template: None,
    passage_template: None,
    default_instruction: None,
    dense_dirs: &[],
    mrl: false,
    layer_norm_after_pooling: false,
    gated: false,
    default_dtype: DType::F32,
    dtypes,
    license: "Apache-2.0",
    size_gb,
    phase: 2,
    weights: WeightsFormat::Safetensors,
    accel_only_dtypes,
    cell_exceptions: &[],
  }
}

/// `jinaai/jina-embeddings-v2-small-en`: the base block shape, 512 wide with eight heads on the power-of-two ALiBi
/// branch; no `Normalize` module, and at its 8192 default an eight-head additive mask of 2.1 GB at batch 1.
const SMALL_EN: Entry = Entry {
  cuda: Support::Verified,
  cell_exceptions: T4_BF16_UNTESTED,
  ..jina(
    "jinaai/jina-embeddings-v2-small-en",
    512,
    0.07,
    Support::Verified,
    DtypeSupport::verified(),
    &[],
  )
};

/// `jinaai/jina-embeddings-v2-base-en`: the base block shape with twelve heads, whose ALiBi slopes take the
/// interpolated branch and are not monotonic in head order.
const BASE_EN: Entry = Entry {
  cuda: Support::Verified,
  cell_exceptions: T4_BF16_UNTESTED,
  ..jina(
    "jinaai/jina-embeddings-v2-base-en",
    768,
    0.27,
    Support::Verified,
    DtypeSupport::verified(),
    &[],
  )
};

/// `jinaai/jina-embeddings-v2-base-de`: the base block shape over a byte-level BPE that keeps a whitespace-only input
/// as six tokens; it pads with its `pad_token_id`, `<s>`, and its F16 on the CPU is `NaN`, so it is refused there.
const BASE_DE: Entry = jina(
  "jinaai/jina-embeddings-v2-base-de",
  768,
  0.32,
  Support::Verified,
  DtypeSupport::verified(),
  &[DType::F16],
);

/// `jinaai/jina-embeddings-v2-base-zh`: the base block shape over its own NFC and lowercasing tokenizer, which drops
/// a whitespace-only input; its F16 on the CPU is `NaN` for some inputs, so it is refused there.
const BASE_ZH: Entry = jina(
  "jinaai/jina-embeddings-v2-base-zh",
  768,
  0.32,
  Support::Verified,
  DtypeSupport::verified(),
  &[DType::F16],
);

/// `jinaai/jina-embeddings-v2-base-es`: the QK-norm block shape, a LayerNorm over the full query and key
/// projections before the heads split; read as the base shape, it loads and returns wrong vectors.
const BASE_ES: Entry = jina(
  "jinaai/jina-embeddings-v2-base-es",
  768,
  0.32,
  Support::Verified,
  DtypeSupport::verified(),
  &[],
);

/// `jinaai/jina-embeddings-v2-base-code`: the split-norm block shape, whose feed-forward gates its second half and
/// has no norm or residual of its own; no `Normalize` module.
const BASE_CODE: Entry = jina(
  "jinaai/jina-embeddings-v2-base-code",
  768,
  0.32,
  Support::Verified,
  DtypeSupport::verified(),
  &[],
);

pub(super) const ENTRIES: &[Entry] = &[SMALL_EN, BASE_EN, BASE_DE, BASE_ZH, BASE_ES, BASE_CODE];
