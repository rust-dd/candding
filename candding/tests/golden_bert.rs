#[macro_use]
mod support;

use candding::CanddingError;
use candding::DType;
use candding::TextEmbedding;
use support::Tolerance;

golden_dense!(bge_small_en_v1_5, "BAAI/bge-small-en-v1.5");
golden_dense!(all_minilm_l6_v2, "sentence-transformers/all-MiniLM-L6-v2");
golden_dense!(bge_base_en_v1_5, "BAAI/bge-base-en-v1.5");
golden_dense!(bge_large_en_v1_5, "BAAI/bge-large-en-v1.5");
golden_dense!(bge_small_zh_v1_5, "BAAI/bge-small-zh-v1.5");
golden_dense!(gte_base, "thenlper/gte-base");
golden_dense!(gte_large, "thenlper/gte-large");
golden_dense!(mxbai_embed_large_v1, "mixedbread-ai/mxbai-embed-large-v1");
golden_dense!(
  snowflake_arctic_embed_xs,
  "Snowflake/snowflake-arctic-embed-xs"
);
golden_dense!(
  snowflake_arctic_embed_s,
  "Snowflake/snowflake-arctic-embed-s"
);
golden_dense!(
  snowflake_arctic_embed_m,
  "Snowflake/snowflake-arctic-embed-m"
);
golden_dense!(
  snowflake_arctic_embed_l,
  "Snowflake/snowflake-arctic-embed-l"
);
golden_dense!(
  paraphrase_multilingual_minilm_l12_v2,
  "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
);

// intfloat/multilingual-e5-small is a Phase 2a model whose checkpoint is a BERT; the suite file follows the family.
golden_dense!(multilingual_e5_small, "intfloat/multilingual-e5-small");

golden_dense_dtype!(bge_small_en_v1_5_f16, "BAAI/bge-small-en-v1.5", DType::F16);
golden_dense_dtype!(
  all_minilm_l6_v2_f16,
  "sentence-transformers/all-MiniLM-L6-v2",
  DType::F16
);
golden_dense_dtype!(bge_base_en_v1_5_f16, "BAAI/bge-base-en-v1.5", DType::F16);
golden_dense_dtype!(bge_large_en_v1_5_f16, "BAAI/bge-large-en-v1.5", DType::F16);
golden_dense_dtype!(bge_small_zh_v1_5_f16, "BAAI/bge-small-zh-v1.5", DType::F16);
golden_dense_dtype!(gte_base_f16, "thenlper/gte-base", DType::F16);
golden_dense_dtype!(gte_large_f16, "thenlper/gte-large", DType::F16);
golden_dense_dtype!(
  mxbai_embed_large_v1_f16,
  "mixedbread-ai/mxbai-embed-large-v1",
  DType::F16
);
golden_dense_dtype!(
  snowflake_arctic_embed_xs_f16,
  "Snowflake/snowflake-arctic-embed-xs",
  DType::F16
);
golden_dense_dtype!(
  snowflake_arctic_embed_s_f16,
  "Snowflake/snowflake-arctic-embed-s",
  DType::F16
);
golden_dense_dtype!(
  snowflake_arctic_embed_m_f16,
  "Snowflake/snowflake-arctic-embed-m",
  DType::F16
);
golden_dense_dtype!(
  snowflake_arctic_embed_l_f16,
  "Snowflake/snowflake-arctic-embed-l",
  DType::F16
);
golden_dense_dtype!(
  paraphrase_multilingual_minilm_l12_v2_f16,
  "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
  DType::F16
);
golden_dense_dtype!(
  multilingual_e5_small_f16,
  "intfloat/multilingual-e5-small",
  DType::F16
);

golden_dense_dtype!(
  bge_small_en_v1_5_bf16,
  "BAAI/bge-small-en-v1.5",
  DType::BF16
);
golden_dense_dtype!(
  all_minilm_l6_v2_bf16,
  "sentence-transformers/all-MiniLM-L6-v2",
  DType::BF16
);
golden_dense_dtype!(bge_base_en_v1_5_bf16, "BAAI/bge-base-en-v1.5", DType::BF16);
golden_dense_dtype!(
  bge_large_en_v1_5_bf16,
  "BAAI/bge-large-en-v1.5",
  DType::BF16
);
golden_dense_dtype!(
  bge_small_zh_v1_5_bf16,
  "BAAI/bge-small-zh-v1.5",
  DType::BF16
);
golden_dense_dtype!(gte_base_bf16, "thenlper/gte-base", DType::BF16);
golden_dense_dtype!(gte_large_bf16, "thenlper/gte-large", DType::BF16);
golden_dense_dtype!(
  mxbai_embed_large_v1_bf16,
  "mixedbread-ai/mxbai-embed-large-v1",
  DType::BF16
);
golden_dense_dtype!(
  snowflake_arctic_embed_xs_bf16,
  "Snowflake/snowflake-arctic-embed-xs",
  DType::BF16
);
golden_dense_dtype!(
  snowflake_arctic_embed_s_bf16,
  "Snowflake/snowflake-arctic-embed-s",
  DType::BF16
);
golden_dense_dtype!(
  snowflake_arctic_embed_m_bf16,
  "Snowflake/snowflake-arctic-embed-m",
  DType::BF16
);
golden_dense_dtype!(
  snowflake_arctic_embed_l_bf16,
  "Snowflake/snowflake-arctic-embed-l",
  DType::BF16
);
golden_dense_dtype!(
  paraphrase_multilingual_minilm_l12_v2_bf16,
  "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
  DType::BF16
);
golden_dense_dtype!(
  multilingual_e5_small_bf16,
  "intfloat/multilingual-e5-small",
  DType::BF16
);
