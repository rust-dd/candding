use candle_core::DType;

use super::DtypeSupport;
use super::Family;
use super::Support;
use super::WeightsFormat;
use super::entry::Entry;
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
  }
}

/// `"model_type": "bert"` with `"position_embedding_type": "alibi"`, which is what tells it from the fourteen
/// registered BERT entries. Four layers, 512 hidden, eight heads and a 2048 intermediate make it the only one of
/// the six that is not 768 wide, and the only one whose eight heads take ALiBi's power-of-two slope branch. Its
/// header has no `layer_norm_q` and no `layer_norm_1`, so it is the base block shape. Its `modules.json` is
/// `[Transformer, Pooling]` with no `Normalize`, and `Entry::descriptor()` describes it as normalizing anyway.
/// `default_max_length` is 8192, its own `sentence_bert_config.json` value: at that length the additive mask is
/// 2.1 GB at batch 1 with eight heads, so a caller near the limit pairs `.max_length(n)` with a small batch.
/// Verified on 2026-09-12: F32 and F16 against the fp32 sentence-transformers reference on CPU and on Metal,
/// BF16 on Metal, which is every run candle can make of it, and parity against CPU at cosine >= 0.999.
const SMALL_EN: Entry = jina(
  "jinaai/jina-embeddings-v2-small-en",
  512,
  0.07,
  Support::Verified,
  DtypeSupport::verified(),
  &[],
);

/// Twelve heads, which take ALiBi's interpolated slope branch: heads 0 through 7 are `2^-1 … 2^-8` and heads 8
/// through 11 are `2^-0.5 … 2^-3.5`, so the sequence is not monotonic in head order. The base block shape. At
/// 8192 the additive mask is 3.2 GB at batch 1 and 103 GB at batch 32, which is the reason the family page states
/// the batch-size rule rather than mentioning it.
/// Verified on 2026-09-12: F32 and F16 against the fp32 sentence-transformers reference on CPU and on Metal,
/// BF16 on Metal, which is every run candle can make of it, and parity against CPU at cosine >= 0.999.
const BASE_EN: Entry = jina(
  "jinaai/jina-embeddings-v2-base-en",
  768,
  0.27,
  Support::Verified,
  DtypeSupport::verified(),
  &[],
);

/// German and English, a 61056-entry byte-level BPE with RoBERTa-style specials where the two English models
/// carry a 30528-entry WordPiece. The base block shape; its header is `base-en`'s with the wider vocabulary.
/// `config.json` declares `"pad_token_id": 0`, which is `<s>` rather than `<pad>`, and candding pads with it
/// because `read_pad_token` takes the config first; it cannot reach a real token's output, because
/// `padding_with_bias` floors every padded key column and mean pooling divides by the row length.
/// Its byte-level BPE keeps a whitespace-only input as six tokens. Nine of the 32 catalog tokenizers keep one,
/// but this was the first of them whose reference ran in an environment that stripped its inputs, which is how
/// that defect surfaced.
/// Verified on 2026-09-12: F32 against the fp32 sentence-transformers reference on CPU and on Metal, F16 and BF16
/// on Metal, and parity against CPU at cosine >= 0.999. **F16 on CPU returns an all-NaN vector** for every input
/// measured, the empty string's two tokens included, where F32 on the same device is exact: candle's CPU f16
/// matmul accumulates in f16 and the Metal path does not, and this checkpoint's largest weight is 20.4 against
/// base-en's 4.8.
const BASE_DE: Entry = jina(
  "jinaai/jina-embeddings-v2-base-de",
  768,
  0.32,
  Support::Verified,
  DtypeSupport::verified(),
  &[DType::F16],
);

/// Chinese and English at the base block shape, over its own vocabulary and its own published tokenizer:
/// `Sequence[NFC, Lowercase]` with a `Whitespace` pre-tokenizer, which discards whitespace where `base-de`'s
/// byte-level BPE keeps it. Its `vocab.json` holds 60516 entries against a declared `vocab_size` of 61056, so the
/// embedding table is 540 rows wider than the tokenizer can address and those rows are never reached. `tokenizer_config.json` names `RobertaTokenizer` and the repository
/// publishes `vocab.json` and `merges.txt`, which is the shape a slow-tokenizer rebuild would be built from;
/// sentence-transformers loads `RobertaTokenizerFast` from the published `tokenizer.json` instead, so both pin
/// stages match it and the reference needs no correction. The `long` fixture is 998 tokens here against 1010 for
/// the English models.
/// Verified on 2026-09-12: F32 against the fp32 sentence-transformers reference on CPU and on Metal, F16 and BF16
/// on Metal, and parity against CPU at cosine >= 0.999. **F16 on CPU returns an all-NaN vector for some inputs
/// and not others** — measured finite at two, four and six tokens and NaN at five, six and twelve, so it turns on
/// the content rather than the length. This checkpoint's largest weight is 30.2 against base-en's 4.8.
const BASE_ZH: Entry = jina(
  "jinaai/jina-embeddings-v2-base-zh",
  768,
  0.32,
  Support::Verified,
  DtypeSupport::verified(),
  &[DType::F16],
);

/// Spanish and English, and the second block shape. Its `auto_map` names `jina-bert-v2-qk-devlin-norm-1e-2`, and
/// the only difference that reaches the weights is four tensors per layer: `attention.self.layer_norm_{q,k}`, a
/// LayerNorm over the full 768-wide query and key projections applied before the heads are split. 234 tensors
/// against the three 768-wide siblings' 186. Everything else, including the feed-forward, is the base shape.
/// Taking the header for a base shape leaves the two norms unread, which raises nowhere and changes every score;
/// applying them after `transpose_for_scores` instead does raise, at the forward or at the load depending on
/// which width the norm is built at. What the silent one costs is not stated: no such run has been made.
/// Verified on 2026-09-12: F32 and F16 against the fp32 sentence-transformers reference on CPU and on Metal, BF16
/// on Metal, which is every run candle can make of it, and parity against CPU at cosine >= 0.999. Unlike
/// `base-de` and `base-zh`, F16 on CPU is finite here on every input measured.
const BASE_ES: Entry = jina(
  "jinaai/jina-embeddings-v2-base-es",
  768,
  0.32,
  Support::Verified,
  DtypeSupport::verified(),
  &[],
);

/// Code and English, and the third block shape: the QK norms plus `layer_norm_1` and `layer_norm_2` in the layer
/// and an `up_gated_layer`/`down_layer` feed-forward with no norm and no residual of its own, whose **second**
/// half is the gated one. 258 tensors. Its `modules.json` is `[Transformer, Pooling]` with no `Normalize`, the
/// second of the six like that, and `Entry::descriptor()` describes it as normalizing anyway.
/// Verified on 2026-09-12: F32 and F16 against the fp32 sentence-transformers reference on CPU and on Metal, BF16
/// on Metal, which is every run candle can make of it, and parity against CPU at cosine >= 0.999. F16 on CPU is
/// finite here on every input measured.
const BASE_CODE: Entry = jina(
  "jinaai/jina-embeddings-v2-base-code",
  768,
  0.32,
  Support::Verified,
  DtypeSupport::verified(),
  &[],
);

pub(super) const ENTRIES: &[Entry] = &[SMALL_EN, BASE_EN, BASE_DE, BASE_ZH, BASE_ES, BASE_CODE];
