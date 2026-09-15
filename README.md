# candding

Pure [candle](https://github.com/huggingface/candle) embeddings for Rust, with no ONNX and no `candle-transformers`: every architecture is implemented in this crate on top of `candle-core` and `candle-nn`.

Documentation: https://candding.rust-dd.com

candding aims at the whole embedding side of a retrieval stack: dense, sparse, late-interaction, reranker and image models. The BERT family, Qwen3-Embedding, EmbeddingGemma, the multilingual XLM-RoBERTa encoders, MPNet, JinaBERT, NomicBERT, ModernBERT and GTE ship today; sparse, late-interaction, reranker and image models are next.

## Model status

<!-- models:start -->
| Model | Family | Dim | Pooling | Max length | Dtypes | CPU | Metal | CUDA | License |
|---|---|---|---|---|---|---|---|---|---|
| BAAI/bge-small-en-v1.5 | BERT | 384 | cls | 512 | **f32**✓ f16✓ bf16✓ | ✓ | ✓ | untested | MIT |
| BAAI/bge-base-en-v1.5 | BERT | 768 | cls | 512 | **f32**✓ f16✓ bf16✓ | ✓ | ✓ | untested | MIT |
| BAAI/bge-large-en-v1.5 | BERT | 1024 | cls | 512 | **f32**✓ f16✓ bf16✓ | ✓ | ✓ | untested | MIT |
| BAAI/bge-small-zh-v1.5 | BERT | 512 | cls | 512 | **f32**✓ f16✓ bf16✓ | ✓ | ✓ | untested | MIT |
| sentence-transformers/all-MiniLM-L6-v2 | BERT | 384 | mean | 256 | **f32**✓ f16✓ bf16✓ | ✓ | ✓ | untested | Apache-2.0 |
| thenlper/gte-base | BERT | 768 | mean | 512 | **f32**✓ f16✓ bf16✓ | ✓ | ✓ | untested | MIT |
| thenlper/gte-large | BERT | 1024 | mean | 512 | **f32**✓ f16✓ bf16✓ | ✓ | ✓ | untested | MIT |
| mixedbread-ai/mxbai-embed-large-v1 | BERT | 1024 | cls | 512 | **f32**✓ f16✓ bf16✓ | ✓ | ✓ | untested | Apache-2.0 |
| Snowflake/snowflake-arctic-embed-xs | BERT | 384 | cls | 512 | **f32**✓ f16✓ bf16✓ | ✓ | ✓ | untested | Apache-2.0 |
| Snowflake/snowflake-arctic-embed-s | BERT | 384 | cls | 512 | **f32**✓ f16✓ bf16✓ | ✓ | ✓ | untested | Apache-2.0 |
| Snowflake/snowflake-arctic-embed-m | BERT | 768 | cls | 512 | **f32**✓ f16✓ bf16✓ | ✓ | ✓ | untested | Apache-2.0 |
| Snowflake/snowflake-arctic-embed-l | BERT | 1024 | cls | 512 | **f32**✓ f16✓ bf16✓ | ✓ | ✓ | untested | Apache-2.0 |
| sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 | BERT | 384 | mean | 128 | **f32**✓ f16✓ bf16✓ | ✓ | ✓ | untested | Apache-2.0 |
| intfloat/multilingual-e5-small | BERT | 384 | mean | 512 | **f32**✓ f16✓ bf16✓ | ✓ | ✓ | untested | MIT |
| Qwen/Qwen3-Embedding-0.6B | Qwen3 | 1024 | last_token | 8192 | **f32**✓ f16✓ bf16✓ | ✓ | ✓ | untested | Apache-2.0 |
| Qwen/Qwen3-Embedding-4B | Qwen3 | 2560 | last_token | 8192 | **bf16**✓ f32✓ f16✓ | ✓ | ✓ | untested | Apache-2.0 |
| Qwen/Qwen3-Embedding-8B | Qwen3 | 4096 | last_token | 8192 | **bf16**✓ f16✓ f32? | untested | ✓ | untested | Apache-2.0 |
| google/embeddinggemma-300m | Gemma3 | 768 | mean | 2048 | **f32**✓ bf16✓ f16✗ | ✓ | ✓ | untested | gemma |
| intfloat/multilingual-e5-base | XLM-RoBERTa | 768 | mean | 512 | **f32**✓ f16✓ bf16✓ | ✓ | ✓ | untested | MIT |
| intfloat/multilingual-e5-large | XLM-RoBERTa | 1024 | mean | 512 | **f32**✓ f16✓ bf16✓ | ✓ | ✓ | untested | MIT |
| BAAI/bge-m3 | XLM-RoBERTa | 1024 | cls | 8192 | **f32**✓ f16✓ bf16✓ | ✓ | ✓ | untested | MIT |
| sentence-transformers/paraphrase-multilingual-mpnet-base-v2 | XLM-RoBERTa | 768 | mean | 128 | **f32**✓ f16✓ bf16✓ | ✓ | ✓ | untested | Apache-2.0 |
| sentence-transformers/all-mpnet-base-v2 | MPNet | 768 | mean | 384 | **f32**✓ f16✓ bf16✓ | ✓ | ✓ | untested | Apache-2.0 |
| jinaai/jina-embeddings-v2-small-en | JinaBERT | 512 | mean | 8192 | **f32**✓ f16✓ bf16✓ | ✓ | ✓ | untested | Apache-2.0 |
| jinaai/jina-embeddings-v2-base-en | JinaBERT | 768 | mean | 8192 | **f32**✓ f16✓ bf16✓ | ✓ | ✓ | untested | Apache-2.0 |
| jinaai/jina-embeddings-v2-base-de | JinaBERT | 768 | mean | 8192 | **f32**✓ f16✓ bf16✓ | ✓ | ✓ | untested | Apache-2.0 |
| jinaai/jina-embeddings-v2-base-zh | JinaBERT | 768 | mean | 8192 | **f32**✓ f16✓ bf16✓ | ✓ | ✓ | untested | Apache-2.0 |
| jinaai/jina-embeddings-v2-base-es | JinaBERT | 768 | mean | 8192 | **f32**✓ f16✓ bf16✓ | ✓ | ✓ | untested | Apache-2.0 |
| jinaai/jina-embeddings-v2-base-code | JinaBERT | 768 | mean | 8192 | **f32**✓ f16✓ bf16✓ | ✓ | ✓ | untested | Apache-2.0 |
| nomic-ai/nomic-embed-text-v1 | NomicBERT | 768 | mean | 8192 | **f32**✓ f16✓ bf16✓ | ✓ | ✓ | untested | Apache-2.0 |
| nomic-ai/nomic-embed-text-v1.5 | NomicBERT | 768 | mean | 8192 | **f32**✓ f16✓ bf16✓ | ✓ | ✓ | untested | Apache-2.0 |
| Snowflake/snowflake-arctic-embed-m-long | NomicBERT | 768 | cls | 8192 | **f32**✓ f16✓ bf16✓ | ✓ | ✓ | untested | Apache-2.0 |
| Alibaba-NLP/gte-modernbert-base | ModernBERT | 768 | cls | 8192 | **f32**✓ f16✓ bf16✓ | ✓ | ✓ | untested | Apache-2.0 |
| Alibaba-NLP/gte-multilingual-base | GTE (new) | 768 | cls | 8192 | **f32**✓ f16✓ bf16✓ | ✓ | ✓ | untested | Apache-2.0 |
| Alibaba-NLP/gte-base-en-v1.5 | GTE (new) | 768 | cls | 8192 | **f32**✓ f16✓ bf16✓ | ✓ | ✓ | untested | Apache-2.0 |
<!-- models:end -->

Phases: 0 BERT, 1 Qwen3 and Gemma3, 2 XLM-RoBERTa, MPNet, JinaBERT, NomicBERT, ModernBERT and GTE, 3 sparse, 4 multi-vector and late interaction, 5 rerankers, 6 image and the rest. The table is generated from the registry by `just docs-models`; do not edit it by hand.

## Quick start

```toml
[dependencies]
candding = { git = "https://github.com/rust-dd/candding" }
```

```rust
use candding::TextEmbedding;

fn main() -> candding::Result<()> {
  let model = TextEmbedding::builder("BAAI/bge-small-en-v1.5").build()?;
  let passages = model.passage_embed(&["Embeddings map text to vectors."], None)?;
  let queries = model.query_embed(&["what do embeddings do"], None)?;
  println!("dim {} cosine {}", model.dim(), dot(&queries[0], &passages[0]));
  Ok(())
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
  a.iter().zip(b).map(|(x, y)| x * y).sum()
}
```

The builder picks Metal, then CUDA, then CPU depending on the enabled features, loads in the model's default dtype (F32 unless the registry says otherwise, BF16 for the large Qwen3 models), and truncates to the model's default length. `.device(..)`, `.dtype(..)`, `.max_length(..)`, `.batch_size(..)`, `.revision(..)` and `.descriptor(..)` override that; `embed` skips the query and passage templates, `query_embed_with_instruction` sets the instruction of instruct-style models.

## Models on disk

Models load from the Hugging Face cache. With the default `hf-cli` feature a missing model is fetched by shelling out to the `hf` CLI (`pip install huggingface_hub`); without it the error tells you the exact `hf download` command. A local directory with `config.json`, `tokenizer.json` and safetensors weights works anywhere a model id does.

```bash
cargo run -p candding-cli -- fetch BAAI/bge-small-en-v1.5
cargo run -p candding-cli -- embed BAAI/bge-small-en-v1.5 "hello world" --query
cargo run -p candding-cli -- list-models
cargo run --release -p candding-cli --features metal -- bench BAAI/bge-small-en-v1.5 --device metal
```

## Backends

| Feature | Backend |
|---|---|
| default | CPU |
| `metal` | Apple GPU |
| `cuda`, `cudnn` | NVIDIA |
| `accelerate`, `mkl` | CPU BLAS |

Model code is backend-agnostic; only the attention kernel switches between candle's Metal SDPA and a matmul path. Flash attention on CUDA is planned.

## Testing

Unit tests run offline with `cargo test`. Golden tests compare every model against sentence-transformers references generated by `scripts/gen_reference.py` (cosine ≥ 0.9999 and max-abs ≤ 1e-4 for F32 on CPU, a fixed half-precision column for F16 and BF16), check single-versus-batch agreement, unit norms, truncation, determinism and an STS-B smoke correlation; they need the weights and run with `just test-models`. The 4B and 8B Qwen3 suites run one model per process with `just test-qwen3-large`. `just parity` compares CPU with the compiled accelerator for every model. CI runs the unit tests, the golden suite for two small BERT models and for multilingual-e5-small across its three dtype modules, the raw comparison and the token-count test for Qwen3-Embedding-0.6B and the BF16 refusal checks on every push; the Metal suite runs locally with `just test-metal` or on demand through the manual `metal` workflow. `just test-metal` runs the BERT and Qwen3-Embedding-0.6B suites and parity on Metal, `just test-qwen3-large` the 4B and 8B one model per process; run both before tagging a release. Dependencies are compiled with `opt-level = 3` even in debug builds, so the first build takes longer and dependency debug info is not available.

## License

Apache-2.0 OR MIT. Several family implementations follow Hugging Face text-embeddings-inference; see `NOTICE`.
