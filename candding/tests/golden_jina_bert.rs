#[macro_use]
mod support;

use candding::CanddingError;
use candding::DType;
use candding::TextEmbedding;
use support::Tolerance;

// Eight heads, which take ALiBi's power-of-two slope branch, and the only one of the six with a 512-wide vector.
golden_dense!(
  jina_embeddings_v2_small_en,
  "jinaai/jina-embeddings-v2-small-en"
);
golden_dense_dtype!(
  jina_embeddings_v2_small_en_f16,
  "jinaai/jina-embeddings-v2-small-en",
  DType::F16
);
golden_dense_dtype!(
  jina_embeddings_v2_small_en_bf16,
  "jinaai/jina-embeddings-v2-small-en",
  DType::BF16
);

// Twelve heads, which take ALiBi's interpolated slope branch: the eight powers of two followed by
// 2^-0.5 … 2^-3.5, so the slopes are not monotonic in head order.
golden_dense!(
  jina_embeddings_v2_base_en,
  "jinaai/jina-embeddings-v2-base-en"
);
golden_dense_dtype!(
  jina_embeddings_v2_base_en_f16,
  "jinaai/jina-embeddings-v2-base-en",
  DType::F16
);
golden_dense_dtype!(
  jina_embeddings_v2_base_en_bf16,
  "jinaai/jina-embeddings-v2-base-en",
  DType::BF16
);

// The same twelve-head block shape as base-en over a 61056-entry byte-level BPE with RoBERTa-style specials,
// twice the English vocabulary. Its config declares pad_token_id 0, which is <s> rather than a pad token.
golden_dense!(
  jina_embeddings_v2_base_de,
  "jinaai/jina-embeddings-v2-base-de"
);
// F16 on the CPU is refused for this checkpoint rather than run: there it returns an all-NaN vector for every
// input measured, the empty string included, where F32 on the same device is exact. candle's CPU f16 matmul
// accumulates in f16 and the Metal path does not, and this checkpoint carries weights up to 20.4 against 4.8 for
// base-en. The entry marks the dtype accelerator-only, so this module asserts the builder's refusal on the CPU
// and compares vectors on Metal.
golden_dense_dtype!(
  jina_embeddings_v2_base_de_f16,
  "jinaai/jina-embeddings-v2-base-de",
  DType::F16
);
golden_dense_dtype!(
  jina_embeddings_v2_base_de_bf16,
  "jinaai/jina-embeddings-v2-base-de",
  DType::BF16
);

// The same block shape and vocabulary size as base-de. Its published tokenizer.json is the catalog's only one
// declaring a Sequence[NFC, Lowercase] normalizer with a Whitespace pre-tokenizer over a BPE model, and
// tokenizer_config.json names RobertaTokenizer; sentence-transformers loads the fast form from the published
// file, so neither pin stage has anything to correct and candding replays the same file.
golden_dense!(
  jina_embeddings_v2_base_zh,
  "jinaai/jina-embeddings-v2-base-zh"
);
// F16 on the CPU is refused for this checkpoint too, and it is the reason the refusal is a refusal rather than a
// warning: there it returns an all-NaN vector for some inputs and not others, measured finite at two, four and
// six tokens and NaN at five, six and twelve, so it turns on the content rather than the length and a short smoke
// test proves nothing. This checkpoint carries weights up to 30.2 against 4.8 for base-en.
golden_dense_dtype!(
  jina_embeddings_v2_base_zh_f16,
  "jinaai/jina-embeddings-v2-base-zh",
  DType::F16
);
golden_dense_dtype!(
  jina_embeddings_v2_base_zh_bf16,
  "jinaai/jina-embeddings-v2-base-zh",
  DType::BF16
);

// The QK-norm block shape: layer_norm_q and layer_norm_k over the full hidden width, applied to the query and
// key projections before the head split, with the value projection untouched. Everything else is the base shape.
golden_dense!(
  jina_embeddings_v2_base_es,
  "jinaai/jina-embeddings-v2-base-es"
);
golden_dense_dtype!(
  jina_embeddings_v2_base_es_f16,
  "jinaai/jina-embeddings-v2-base-es",
  DType::F16
);
golden_dense_dtype!(
  jina_embeddings_v2_base_es_bf16,
  "jinaai/jina-embeddings-v2-base-es",
  DType::BF16
);

// The split-norm block shape: the QK norms plus a layer of two post-LayerNorm stages, whose feed-forward carries
// no norm and no residual of its own and gates the second half of the fused projection where the other five gate
// the first. Both of those choices also have unit guards now, in mlp.rs and in model/tests/shapes.rs; this is
// what measures them against the real weights.
golden_dense!(
  jina_embeddings_v2_base_code,
  "jinaai/jina-embeddings-v2-base-code"
);
golden_dense_dtype!(
  jina_embeddings_v2_base_code_f16,
  "jinaai/jina-embeddings-v2-base-code",
  DType::F16
);
golden_dense_dtype!(
  jina_embeddings_v2_base_code_bf16,
  "jinaai/jina-embeddings-v2-base-code",
  DType::BF16
);
