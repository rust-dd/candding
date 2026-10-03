# Changelog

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
- CUDA sits behind the `cuda` and `cudnn` features. The `cuda` workflow builds the golden suites with the `cuda` feature and runs them on an NVIDIA T4, on demand or on a release tag.
- CUDA F32 and F16 are verified on the T4 for the 15 catalog entries CI tests, and their CUDA BF16 is untested, because candle builds no BF16 kernels for the T4's sm_75; the workflow skips BF16 below sm_80. prithivida/Splade_PP_en_v1 is the exception: the registry refuses its F16 and BF16 on every device. Every other entry's CUDA cells are untested, or unsupported for a dtype the registry refuses on every device.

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
- No CUDA BF16 cell is verified, and no CUDA cell outside the 15 entries CI tests.
