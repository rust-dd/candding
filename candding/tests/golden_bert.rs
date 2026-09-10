#[macro_use]
mod support;

use candding::CanddingError;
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
