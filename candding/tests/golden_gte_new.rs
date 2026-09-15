#[macro_use]
mod support;

use candding::CanddingError;
use candding::DType;
use candding::TextEmbedding;
use support::Tolerance;

// CLS pooling; `Normalize` is present in `modules.json`, so the raw pooled output is already unit length before
// candding's own normalization runs; `mrl: true` for the card's own elastic dimension, and a one-row token-type
// table (`type_vocab_size: 1`) added at every position. Rotary is the reference's own NTK table, built once at
// load and applied unconditionally rather than past a trained length, at `rope_theta * factor` = 160000 with the
// uniform frequency-scale constant `factor^(-2/head_dim)` = 0.937084.
golden_dense!(gte_multilingual_base, "Alibaba-NLP/gte-multilingual-base");
golden_dense_dtype!(
  gte_multilingual_base_f16,
  "Alibaba-NLP/gte-multilingual-base",
  DType::F16
);
golden_dense_dtype!(
  gte_multilingual_base_bf16,
  "Alibaba-NLP/gte-multilingual-base",
  DType::BF16
);

// CLS pooling; no `Normalize` module, so the raw pooled output is not unit length on its own; no elastic
// dimension in any of its files, and no token-type table at all (`type_vocab_size: 0`). Rotary is the same
// family's unconditional NTK table, at `rope_theta * factor` = 1000000 with frequency-scale constant
// `factor^(-2/head_dim)` = 0.978572.
golden_dense!(gte_base_en_v1_5, "Alibaba-NLP/gte-base-en-v1.5");
golden_dense_dtype!(
  gte_base_en_v1_5_f16,
  "Alibaba-NLP/gte-base-en-v1.5",
  DType::F16
);
golden_dense_dtype!(
  gte_base_en_v1_5_bf16,
  "Alibaba-NLP/gte-base-en-v1.5",
  DType::BF16
);
