# candding

candding is a pure-[candle](https://github.com/huggingface/candle) embedding library for Rust: every architecture is implemented in the crate itself on top of `candle-core` and `candle-nn`, so embedding models run as native Rust code with no ONNX runtime and no `candle-transformers` dependency.

Documentation: https://candding.rust-dd.com — the [catalog](https://candding.rust-dd.com/docs/models) has the full per-model matrix.

candding covers the embedding side of a retrieval stack: dense, sparse, late-interaction, reranker and image models. Dense output ships today for 35 models across nine families — the BERT family, Qwen3-Embedding, EmbeddingGemma, the multilingual XLM-RoBERTa encoders, MPNet, JinaBERT, NomicBERT, ModernBERT and GTE — SPLADE, bge-m3 and naver/splade-code-06B additionally ship sparse output, and bge-m3, colbert-ir/colbertv2.0 and answerai-colbert-small-v1 ship multi-vector, late-interaction output. Reranker and image models are on the roadmap.

## Quick start

```bash
cargo add candding
```

```rust
use candding::TextEmbedding;

fn main() -> candding::Result<()> {
  let model = TextEmbedding::builder("BAAI/bge-small-en-v1.5").build()?;
  let passages = model.passage_embed(&["Embeddings map text to vectors."], None)?;
  let queries = model.query_embed(&["what do embeddings do"], None)?;
  let score: f32 = queries[0].iter().zip(&passages[0]).map(|(q, p)| q * p).sum();
  println!("dim {} score {score:.4}", model.dim());
  Ok(())
}
```

`.device()`, `.dtype()` and `.max_length()` override the builder's automatic picks; `embed` skips the query and passage templates that `passage_embed` and `query_embed` apply. Details: [getting started](https://candding.rust-dd.com/docs/getting-started).

## Models on disk

Models load from the Hugging Face cache, fetched on demand through the `hf` CLI (`pip install huggingface_hub`) when the default `hf-cli` feature is on; a local directory with `config.json`, `tokenizer.json` and safetensors weights works anywhere a model id does. The `candding-cli` crate wraps fetch, embed, list-models and bench; see [CLI](https://candding.rust-dd.com/docs/cli).

## Backends

Feature flags select the backend: `metal` for Apple GPU, `accelerate` and `mkl` for CPU BLAS; the default build is CPU-only. `cuda` and `cudnn` select candle's own NVIDIA backend the same way, but no workflow or recipe in this repository builds or runs either yet. Model code has no backend branch outside the attention kernel; see [devices and dtypes](https://candding.rust-dd.com/docs/concepts/devices-and-dtypes).

## License

Apache-2.0 OR MIT. Several model implementations are derived from Hugging Face text-embeddings-inference; see `NOTICE`.
