---
name: device-compat
description: Use when touching anything device- or dtype-specific in candding — feature matrix, default dtypes, where backend branches are allowed, known Metal/CUDA op gaps, and how to run parity tests.
---

# Device compatibility

## Features

| Feature | Backend | Notes |
|---|---|---|
| (none) | CPU | always available, F32 for every model whose registry default is F32 |
| `metal` | Apple GPU | `cargo build --features metal`; `device::auto()` prefers it on macOS |
| `cuda` | NVIDIA | needs nvcc; `cudnn` adds cuDNN kernels |
| `accelerate` | CPU BLAS on macOS | optional |
| `mkl` | CPU BLAS on Intel | optional |
| `flash-attn` | CUDA F16/BF16 | planned, not declared yet |

## Rules

- Model code has no `#[cfg]`. The only backend branch is `layers::attention::scaled_dot_product`: Metal uses `candle_nn::ops::sdpa` (head dims 32, 64, 72, 80, 96, 128, 256, but F32 only up to `SDPA_F32_MAX_HEAD_DIM` = 128; mask shape `(batch, heads, seq, seq)` in the query dtype; softcapping 1.0), everything else uses matmul + softmax.
- `candle_nn::ops::sdpa` has no CPU implementation; calling it on CPU errors.
- The default dtype is the descriptor's `default_dtype` (F32; BF16 for Qwen3-Embedding-4B and -8B and for Qwen3-Reranker-4B). candle 0.11 has no CPU BF16 matmul: `resolve_dtype` in `embed/builder.rs` refuses an explicit BF16 on CPU and turns a BF16 default into F32 with a warning. F16 additive masks use -65504. F16 on CPU warns because candle accumulates f16 matmuls in f16; the dense BERT checkpoints clear their tolerance column on CPU anyway, but Qwen3-Embedding-0.6B does not (cosine 0.9971 on its one-token fixture), so the builder refuses its CPU F16 and the 4B's with it, and no reranker clears its per-checkpoint ceiling there (Known gaps below).
- Tensors that come from `to_vec*` must be `F32` first: call `to_dtype(DType::F32)` in `embed::postprocess::to_rows`.

## Parity

```bash
cargo test -p candding --features metal,model-tests --test parity
cargo test -p candding --features cuda,model-tests --test parity
```

Parity compares `device::auto()` against CPU per input with cosine ≥ 0.999. Models above 4 GB (Qwen3-Embedding-4B and -8B) are excluded from parity and get their Metal status from the golden suite run with `CANDDING_TEST_DEVICE=auto`, one model per process (`just test-qwen3-large`). A model that fails parity on a backend is marked CPU-only in the catalog until fixed; do not skip the test.

## Known gaps

Record any op that errors or is slow on a backend here with the candle version, so the next port does not rediscover it.

- candle 0.11 Metal: `sdpa` full path rejects F32 at head dim 512; dropped from `SDPA_HEAD_DIMS`, so a head dim of 512 falls back to the matmul path on every backend.
- candle 0.11 CPU: `matmul` supports F16, F32 and F64 only; BF16 errors with `UnsupportedDTypeForOp`, which is why the builder refuses it.
- candle 0.11 Metal SDPA: `do_causal` is honoured by the full kernel, so causal models pass no mask on Metal; GQA is native when the query heads are a multiple of the kv heads.
- candle 0.11 CPU f16 matmul accumulates in f16: Qwen3-Embedding-0.6B in F16 on CPU reaches only cosine 0.9971 against fp32 on a one-token input (Metal F16 passes), so the 0.6B and the 4B carry `accel_only_dtypes: &[DType::F16]` and the builder refuses their CPU F16, the 4B's on the 0.6B's measurement since the 4B has not run F16 on the CPU, and their golden F16 modules are refusal checks there; the dense BERT family's shorter sequences and smaller hidden sizes keep the same accumulation inside the half-precision column even on CPU, so its F16 is verified there too. The four rerankers do not clear theirs on CPU: a reranker's F16 ceiling is twice PyTorch's own worst F16 deviation on the same 81 pairs, and candding's CPU F16 worst pair is 14.702 times PyTorch's figure for `cross-encoder/ms-marco-MiniLM-L6-v2` (the BERT-family one), 3.685 times for `jinaai/jina-reranker-v1-tiny-en`, 8.825 times for `BAAI/bge-reranker-base` and 27.865 times for `BAAI/bge-reranker-v2-m3`, against at most 1.153 times on Metal (`.superpowers/sdd/phase-5a-part-4b/115-candle-vs-reference-ratios.md`). All four carry `accel_only_dtypes: &[DType::F16]`, so the builder refuses their CPU F16 and the golden F16 modules are refusal checks there. The Qwen3 rerankers miss there too: `Qwen/Qwen3-Reranker-0.6B`'s CPU F16 worst pair is 21.9 times PyTorch's own F16 deviation, and `-4B`'s first query already 9.6 times. `Qwen/Qwen3-Reranker-4B` is also the one reranker whose Metal F16 misses: its first query reaches 3.5 times PyTorch's own MPS F16 deviation where every other reranker's Metal F16 stays within 1.153 times, so its F16 is `Unsupported` on every device; why is not measured (its MLP dot products run over 9728 elements against the 0.6B's 3072, which fits half-precision accumulation, but that is a hypothesis). **`jinaai/jina-embeddings-v2-base-de` and `-base-zh` do not drift, they return `NaN`**: `base-de` for every input measured including the empty string, `base-zh` for some inputs and not others, so a short smoke test proves nothing about a long one. F32 on the same device and F16 on Metal are both exact for them, and their largest weights are 20.4 and 30.2 against 4.8 for `base-en`. Because `DtypeSupport` is per dtype and `Support` is per device with no cross product, an `Entry`-only `accel_only_dtypes` carries this and `reject_unsupported_dtype` refuses the combination; marking f16 `Unsupported` would have refused the Metal runs that pass.
- candle 0.11 Metal: the fused LayerNorm kernel accumulates its mean and variance in float but casts both back to the input dtype before normalizing, so a BF16 subtraction rounds two eight-bit mantissas against each other on every call; a 12-layer BERT does that twenty-five times, which used to cost thenlper/gte-base and gte-large the half-precision floor. `layers::layer_norm::LayerNorm` upcasts to F32 before the op and casts the result back, one extra cast per call.
- candle 0.11 Metal: `VarBuilder::from_mmaped_safetensors` casts on the device and the allocator keeps the dropped source buffers resident; a BF16 checkpoint loaded as F32 wires both copies and past about 15 GB the forward returns zeros. candding loads through `weights::var_builder`, which casts on the CPU first.
- A per-head attention bias makes the mask `(batch, heads, seq, seq)` whenever any row is padded, where every other family keeps its padding term at `(batch, 1, 1, seq)`: at MPNet's 384-token default with a batch of 32 and twelve heads that is about 226 MB of F32 resident, and roughly twice that transiently while `padding_with_bias` composes it. It is the price of carrying the bias through `AttentionMask` instead of a second argument to `scaled_dot_product`.
- Bidirectional sliding-window masks are materialized as `(batch, 1, seq, seq)` tensors (pre-broadcast to the heads on Metal); at the 2048-token limit with a batch of 32 that is 512 MB per mask, which is why long-input batching stays on the roadmap.
- candle 0.11 Metal: the SDPA kernel cannot build an F32 pipeline at head sizes above 128 because one query tile already claims the whole 32 KB a threadgroup gets, so `layers::attention` sends those to the matmul path (`SDPA_F32_MAX_HEAD_DIM`).
- candle 0.11 Metal: SDPA divides by a zero softmax sum and returns NaN when a mask leaves a query row with no visible key, which is why `AttentionMask::sliding` always keeps a position's own key.
- candle 0.11: `impl SimpleBackend for PthTensors` does `to_device` then `to_dtype`, the device-side cast `weights::var_builder` exists to avoid, so candding wraps `PthTensors` itself rather than calling `VarBuilder::from_pth`. `PthTensors::get` also reopens the zip for every tensor, which makes a first load of a 391-tensor pickle noticeably slower than a memory-mapped safetensors load.
- candle 0.11's Metal allocator reuses a buffer when its `Arc` strong count is 1 (`metal_backend/device.rs`, the doc comment on `buffers`), which its own comment says needs the order of operations guaranteed. Concurrent forwards on one `MetalDevice` — a golden module's parallel tests sharing one `OnceLock` model, or a `TextEmbedding` on Metal called from several threads — could therefore read a reclaimed buffer, and a `Device::Metal` can be cloned into several `TextEmbedding`s that then share one `MetalDevice` and its buffer pool. `TextEmbedding::embed_chunk` now serializes every Metal forward in the process behind one static lock (an earlier version scoped the lock to one instance, which does not cover a cloned, shared device); CPU takes no lock, because nothing needs one there — `run` loops over chunks sequentially on every backend by construction, and callers on separate threads are simply not serialized on CPU. No run in this harness ever caught the hazard above failing for one instance alone, with or without a lock: `golden_jina_bert jina_embeddings_v2_base_de::` alone in parallel ran 11/11 three times with no lock and 11/11 three times with the per-instance lock. What repeatedly failed instead was many models in parallel at once, each with its own device by construction (`support::test_device()` calls `device::auto()` fresh per golden module, never a shared one): 141/141 serially, always; in parallel, one clean run and one with 8 failures at a26600e (before the 2026-09-12 bug-fix series), 9 then 11 failures at the commit after it, and — with the per-instance lock — 141/141 three times and 136/141 twice across two independent measurements, five failures each time, shaped as `single_matches_batch`, a reference comparison, `sts_smoke`, `deterministic` or `unit_norm_when_normalized`. With the process-wide lock, the jina suite ran 141/141 in parallel three times and the full `test-metal` recipe ran fully green twice in a row, so Metal suites run in parallel again (`test-qwen3-large` keeps its own flag regardless: one large model per process, for memory).
