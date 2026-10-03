#[macro_use]
mod support;

use candding::CanddingError;
use candding::DType;
use candding::TextEmbedding;
use support::Tolerance;

// Every fixture is under 2048 tokens, so the NTK-scaled rotary branch goes unverified.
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

// As for `v1`, no fixture reaches the NTK-scaled branch past 2048 positions.
golden_dense!(
  snowflake_arctic_embed_m_long,
  "Snowflake/snowflake-arctic-embed-m-long"
);
golden_dense_dtype!(
  snowflake_arctic_embed_m_long_f16,
  "Snowflake/snowflake-arctic-embed-m-long",
  DType::F16
);
golden_dense_dtype!(
  snowflake_arctic_embed_m_long_bf16,
  "Snowflake/snowflake-arctic-embed-m-long",
  DType::BF16
);
