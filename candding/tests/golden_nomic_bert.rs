#[macro_use]
mod support;

use candding::CanddingError;
use candding::DType;
use candding::TextEmbedding;
use support::Tolerance;

// Mean pooling, Normalize module present, rotary at base 1000 with dynamic NTK scaling past 2048 trained
// positions, which no fixture reaches: every fixture is under 2048 tokens, so these modules verify the base-1000
// table and nothing about the scaled branch.
golden_dense!(nomic_embed_text_v1, "nomic-ai/nomic-embed-text-v1");
golden_dense_dtype!(
  nomic_embed_text_v1_f16,
  "nomic-ai/nomic-embed-text-v1",
  DType::F16
);
golden_dense_dtype!(
  nomic_embed_text_v1_bf16,
  "nomic-ai/nomic-embed-text-v1",
  DType::BF16
);

// Mean pooling with no Normalize module, a LayerNorm on the pooled vector before Matryoshka truncation, and no
// rotary scaling: the reference embeds it to 8192 tokens on unscaled frequencies past its 2048 trained positions.
golden_dense!(nomic_embed_text_v1_5, "nomic-ai/nomic-embed-text-v1.5");
golden_dense_dtype!(
  nomic_embed_text_v1_5_f16,
  "nomic-ai/nomic-embed-text-v1.5",
  DType::F16
);
golden_dense_dtype!(
  nomic_embed_text_v1_5_bf16,
  "nomic-ai/nomic-embed-text-v1.5",
  DType::BF16
);
