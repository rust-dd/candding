# Changelog

## Unreleased

- Sentence-T5 Base and GTR-T5 Base add 768-dimensional text embeddings for sentence similarity and passage retrieval. [T5 encoders](https://candding.rust-dd.com/docs/models/t5)
- Jina embeddings v3 adds five trained task adapters for retrieval, classification, separation and text matching. Rust, Python and the CLI can select an adapter for each call. [Jina v3](https://candding.rust-dd.com/docs/models/xlm_roberta_flash)
- Qwen3-Embedding-0.6B loads the official Q8_0 GGUF from the Hub or a local file, with F32 activations. [Qwen3](https://candding.rust-dd.com/docs/models/qwen3)
- Multilingual GTE now returns sparse token weights through `SparseTextEmbedding` alongside its existing dense vectors. [GTE](https://candding.rust-dd.com/docs/models/gte_new)

## 0.2.0 - 2026-12-11

- OpenAI CLIP ViT-B/32 and Jina CLIP v1 now embed images and text in each model's shared vector space. Rust and Python expose `ImageEmbedding`, and the CLI accepts PNG and JPEG paths with `candding embed --image`.
- ColPali v1.3 adds document-page and query embeddings through `MultiVectorImageEmbedding`. Store the token matrices and score them with MaxSim. Its default CPU and Metal profiles use F16 language weights with F32 computation.
- Native GTE rotary configurations now load with their declared rotary settings.
- The Python package includes a two-image CLIP example, and the wheel tests compare its rankings with the reference on Linux CPU and Apple Metal. The [multimodal benchmarks](https://candding.rust-dd.com/docs/benchmarks) report warm inference latency and peak process memory on an M4 Max.

## 0.1.0 - 2026-10-03

The first release of `candding`: embedding models implemented in the crate on `candle-core` and `candle-nn`, with no ONNX runtime and no `candle-transformers`. It needs Rust 1.94 or newer.

### Models

| Output | Models | Families |
|---|---|---|
| Dense | 35 | BERT (14), JinaBERT (6), XLM-RoBERTa (4), Qwen3 (3), NomicBERT (3), GTE (2), Gemma3 (1), MPNet (1), ModernBERT (1) |
| Sparse | 6 | BERT (2), XLM-RoBERTa (1), Qwen3 (1), JinaBERT (1), and BM25 with no encoder (1) |
| Multi-vector | 4 | BERT (2), XLM-RoBERTa (1), XLM-RoBERTa flash (1) |
| Rerank | 8 | Qwen3 (3), XLM-RoBERTa (2), BERT (1), JinaBERT (1), XLM-RoBERTa flash (1) |

The [model catalog](https://candding.rust-dd.com/docs/models) lists every model with its status per device and dtype.

### Devices and dtypes

- Each catalog row carries a status for every pair of device and dtype (F32, F16, BF16). CPU and Apple Metal are verified per cell against golden references, so one dtype can be verified on a device where another is not.
- BF16 is refused on CPU, and a BF16 default falls back to F32 there.
- A model whose weights cannot fit is refused before any weight is read, with `CanddingError::InsufficientMemory` naming both sizes. The budget is what Metal or CUDA has free, and on the CPU the machine's physical memory, since past its free pages the system swaps; a model not yet downloaded is checked against its catalog size before the download.
- The default dtype is F32, except BF16 for Qwen/Qwen3-Embedding-4B, Qwen/Qwen3-Embedding-8B, Qwen/Qwen3-Reranker-4B and Qwen/Qwen3-Reranker-8B.
- CUDA sits behind the `cuda` and `cudnn` features. The `cuda` workflow builds the golden suites with the `cuda` feature and runs them on an NVIDIA T4, on demand or on a release tag; on demand, `sweep: full` runs every entry but the non-commercial ones, fetching gated repositories with an `HF_TOKEN` secret and skipping a module whose weights the T4 cannot hold.
- CUDA F32 is verified on the T4 for 44 of the 53 catalog entries and CUDA F16 for 40, by the full sweep. The rest are Qdrant/bm25, which has no device axis, the three non-commercial entries, which CI never fetches, google/embeddinggemma-300m, whose repository is gated, the F32 of the Qwen3 4B and 8B models, whose weights take 16 GB or more, and the F16 cells under Known gaps. CUDA BF16 is untested, because candle builds no BF16 kernels for the T4's sm_75; the workflow skips BF16 below sm_80. A dtype the registry refuses on every device reads unsupported on CUDA too.

### Model files

- Models load from the Hugging Face cache or from a local directory.
- The default `download` feature fetches a missing model from the Hugging Face Hub in Rust, through `hf-hub`, with no Python involved: `HF_TOKEN` unlocks a gated repository, and `HF_HUB_OFFLINE` keeps every download off the network. Without the feature, candding reads only the cache and local directories.
- The download writes the cache itself: it names every blob by the hash it computes, builds every other path from a commit and file paths it has checked, never from a response header, and holds a lock per repository, so concurrent fetches of one model wait for each other.
- Linux and macOS are the supported platforms; Windows is not tested. The `download` feature compiles `aws-lc-sys` from C, so it needs a C compiler.

### Python

- `pip install candding` installs bindings for all five model types, with the Rust method names and NumPy arrays as output, as abi3 wheels for CPython 3.9 and newer on Linux x86-64 and aarch64 and on macOS on Apple Silicon with Metal.

### Known gaps

- Memory-bound reranker cells: Qwen/Qwen3-Reranker-4B F32 is pending on CPU and untested on Metal; Qwen/Qwen3-Reranker-8B F32 is untested on both devices and its F16 is untested on Metal.
- Qwen/Qwen3-Embedding-8B: F32, 32 GB of weights, is untested on both devices, and F16 is untested on CPU.
- No CUDA BF16 cell is verified. CUDA F16 is refused for jinaai/jina-embeddings-v2-base-de and -base-zh, which return NaN vectors on the T4 as on the CPU, and for Qwen/Qwen3-Reranker-0.6B, whose F16 scores miss their ceiling there, the first at 1.06 times it. It is untested for Qwen/Qwen3-Embedding-8B and Qwen/Qwen3-Reranker-8B, which do not fit the T4's 16 GB in F16.
