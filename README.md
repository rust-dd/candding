# candding

candding is a pure-[candle](https://github.com/huggingface/candle) embedding library for Rust: every architecture is implemented in the crate itself on top of `candle-core` and `candle-nn`, so embedding models run as native Rust code with no ONNX runtime and no `candle-transformers` dependency.

Documentation: https://candding.rust-dd.com — the [catalog](https://candding.rust-dd.com/docs/models) has the full per-model matrix.

candding covers the embedding side of a retrieval stack, with dense, sparse, late-interaction and reranker models today. Dense output ships for 35 models across nine families — the BERT family, Qwen3-Embedding, EmbeddingGemma, the multilingual XLM-RoBERTa encoders, MPNet, JinaBERT, NomicBERT, ModernBERT and GTE. Sparse output ships for six models, prithivida/Splade_PP_en_v1, BAAI/bge-m3, naver/splade-code-06B, jinaai/jina-embeddings-v2-small-en (the MiniCOIL head, published as Qdrant/minicoil-v1), sentence-transformers/all-MiniLM-L6-v2 (the BM42 head, published as Qdrant/all_miniLM_L6_v2_with_attentions) and Qdrant/bm25; multi-vector, late-interaction output for four, BAAI/bge-m3, colbert-ir/colbertv2.0, answerdotai/answerai-colbert-small-v1 and jinaai/jina-colbert-v2; and reranking for eight, cross-encoder/ms-marco-MiniLM-L6-v2, jinaai/jina-reranker-v1-tiny-en, BAAI/bge-reranker-base, BAAI/bge-reranker-v2-m3, jinaai/jina-reranker-v2-base-multilingual and the three Qwen/Qwen3-Reranker sizes, 0.6B, 4B and 8B. Image models and Qdrant's Constella retrieval family are on the [roadmap](https://candding.rust-dd.com/docs/roadmap).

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

Models load from the Hugging Face cache, and the default `download` feature fetches a missing one from the Hub in Rust, with no Python involved; a local directory with `config.json`, `tokenizer.json` and safetensors weights works anywhere a dense model id does, and with the sparse, multi-vector and rerank builders once they are given a descriptor. The `candding-cli` crate wraps list-models, describe, fetch, embed, rerank and bench; see [CLI](https://candding.rust-dd.com/docs/cli).

## Backends

Feature flags select the backend: `metal` for Apple GPU, `accelerate` and `mkl` for CPU BLAS; the default build is CPU-only. `cuda` and `cudnn` select candle's own NVIDIA backend the same way; the `cuda` workflow builds the golden suites with the `cuda` feature and runs them on an NVIDIA T4, and every CUDA cell reads untested until its results land. Model code has no backend branch outside the attention kernel; see [devices and dtypes](https://candding.rust-dd.com/docs/concepts/devices-and-dtypes).

## Requirements

| Requirement | Needed for |
|---|---|
| Rust 1.94 or newer | every build |
| A C compiler | the default `download` feature, whose TLS stack compiles `aws-lc-sys` from C |
| NASM | the `download` feature on Windows x86 and x86-64; on x86-64, `AWS_LC_SYS_PREBUILT_NASM=1` uses prebuilt objects instead |

CMake is not needed: `aws-lc-sys` asks for it only in its FIPS build, which candding does not use. With `default-features = false` the download stack and its C build are left out, and the builders read only the Hugging Face cache and local directories. The aws-lc-rs [requirements](https://aws.github.io/aws-lc-rs/requirements/index.html) page has the details per platform.

## License

Apache-2.0 OR MIT. Several model implementations are derived from Hugging Face text-embeddings-inference; see `NOTICE`.
