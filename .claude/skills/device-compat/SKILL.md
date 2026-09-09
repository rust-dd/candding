---
name: device-compat
description: Use when touching anything device- or dtype-specific in candding — feature matrix, default dtypes, where backend branches are allowed, known Metal/CUDA op gaps, and how to run parity tests.
---

# Device compatibility

## Features

| Feature | Backend | Notes |
|---|---|---|
| (none) | CPU | always available, F32 default |
| `metal` | Apple GPU | `cargo build --features metal`; `device::auto()` prefers it on macOS |
| `cuda` | NVIDIA | needs nvcc; `cudnn` adds cuDNN kernels |
| `accelerate` | CPU BLAS on macOS | optional |
| `mkl` | CPU BLAS on Intel | optional |
| `flash-attn` | CUDA F16/BF16 | planned, not declared yet |

## Rules

- Model code has no `#[cfg]`. The only backend branch is `layers::attention::scaled_dot_product`: Metal uses `candle_nn::ops::sdpa` (head dims 32, 64, 72, 80, 96, 128, 256; mask shape `(batch, heads, seq, seq)` in the query dtype; softcapping 1.0), everything else uses matmul + softmax.
- `candle_nn::ops::sdpa` has no CPU implementation; calling it on CPU errors.
- Default dtype is F32 everywhere. F16 and BF16 are opt-in via the builder; F16 additive masks use `-65504`.
- Tensors that come from `to_vec*` must be `F32` first: call `to_dtype(DType::F32)` in `embed::postprocess::to_rows`.

## Parity

```bash
cargo test -p candding --features metal,model-tests --test parity
cargo test -p candding --features cuda,model-tests --test parity
```

Parity compares `device::auto()` against CPU per input with cosine ≥ 0.999. A model that fails parity on a backend is marked CPU-only in the README table until fixed; do not skip the test.

## Known gaps

Record any op that errors or is slow on a backend here with the candle version, so the next port does not rediscover it.

- candle 0.11 Metal: `sdpa` full path rejects F32 at head dim 512; dropped from `SDPA_HEAD_DIMS`, so a head dim of 512 falls back to the matmul path on every backend.
