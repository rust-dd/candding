# candding

Pure [candle](https://github.com/huggingface/candle) embeddings for Rust. Dense, sparse, late-interaction, reranker and image models on CPU, Apple Metal and NVIDIA CUDA. No ONNX.

Work in progress. See the model status table below.

## Model status

| Model | Family | Dim | Pooling | CPU | Metal | CUDA | Status |
|---|---|---|---|---|---|---|---|
| BAAI/bge-small-en-v1.5 | BERT | 384 | cls | ✓ | pending | untested | done |
| BAAI/bge-base-en-v1.5 | BERT | 768 | cls | ✓ | pending | untested | done |
| BAAI/bge-large-en-v1.5 | BERT | 1024 | cls | ✓ | pending | untested | done |
| BAAI/bge-small-zh-v1.5 | BERT | 512 | cls | ✓ | pending | untested | done |
| sentence-transformers/all-MiniLM-L6-v2 | BERT | 384 | mean | ✓ | pending | untested | done |
| thenlper/gte-base | BERT | 768 | mean | ✓ | pending | untested | done |
| thenlper/gte-large | BERT | 1024 | mean | ✓ | pending | untested | done |
| mixedbread-ai/mxbai-embed-large-v1 | BERT | 1024 | cls | ✓ | pending | untested | done |
| Snowflake/snowflake-arctic-embed-xs | BERT | 384 | cls | ✓ | pending | untested | done |
| Snowflake/snowflake-arctic-embed-s | BERT | 384 | cls | ✓ | pending | untested | done |
| Snowflake/snowflake-arctic-embed-m | BERT | 768 | cls | ✓ | pending | untested | done |
| Snowflake/snowflake-arctic-embed-l | BERT | 1024 | cls | ✓ | pending | untested | done |
| sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 | BERT | 384 | mean | ✓ | pending | untested | done |
