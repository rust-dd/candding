# candding

Pure [candle](https://github.com/huggingface/candle) embeddings for Rust, with no ONNX and no `candle-transformers`: every architecture is implemented in this crate on top of `candle-core` and `candle-nn`.

Documentation: https://candding.rust-dd.com

candding aims at the whole embedding side of a retrieval stack: dense, sparse, late-interaction, reranker and image models. The BERT family, Qwen3-Embedding, EmbeddingGemma, the multilingual XLM-RoBERTa encoders, MPNet, JinaBERT, NomicBERT, ModernBERT and GTE ship dense today, and SPLADE and bge-m3 ship sparse; late-interaction, reranker and image models are next.

## Model status

35 models across those nine families are verified on CPU and Metal in F32, F16 and BF16, except `Qwen/Qwen3-Embedding-8B` (untested on CPU and in F32) and `google/embeddinggemma-300m` (F16 unsupported); CUDA compiles but is not yet verified. The full per-model matrix is the [catalog](https://candding.rust-dd.com/docs/models).

## Quick start

Add `candding = { git = "https://github.com/rust-dd/candding" }` to `Cargo.toml`.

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

`.device()`, `.dtype()` and `.max_length()` override the builder's automatic picks; `embed` skips the query and passage templates that `passage_embed` and `query_embed` apply. More: [getting started](https://candding.rust-dd.com/docs/getting-started).

## Models on disk

Models load from the Hugging Face cache, fetched on demand through the `hf` CLI (`pip install huggingface_hub`) when the default `hf-cli` feature is on; a local directory with `config.json`, `tokenizer.json` and safetensors weights works anywhere a model id does. The `candding-cli` crate wraps fetch, embed, list-models and bench; see [CLI](https://candding.rust-dd.com/docs/cli).

## Backends

Feature flags select the backend: `metal` for Apple GPU, `cuda` and `cudnn` for NVIDIA, `accelerate` and `mkl` for CPU BLAS; the default build is CPU-only. Model code has no backend branch outside the attention kernel; see [devices and dtypes](https://candding.rust-dd.com/docs/concepts/devices-and-dtypes).

## License

Apache-2.0 OR MIT. Several model implementations are derived from Hugging Face text-embeddings-inference; see `NOTICE`.
