//! `MultiVectorTolerance` and the column it selects — the multi-vector counterpart of `dense::Tolerance`, but
//! per-row rather than per-pooled-vector: `cosine`/`max_abs` compare one row against its own positional
//! counterpart, the same way `dense::assert_close` compares one pooled vector. `score_max_abs` is new: it bounds
//! how far a full late-interaction score (`multi_vector::late_interaction_score_for`, over candding's own rows)
//! may drift from the same formula computed the reference's own way over its own, independently forward-passed
//! rows — two separate computations feeding one formula, not the same number checked twice, so its own ceiling is
//! not simply `max_abs` scaled up: a MaxSim sum touches every real query row once, so per-row noise below
//! `max_abs` can still accumulate across a query's own row count.

use candding::Device;
use candle_core::DType;

pub struct MultiVectorTolerance {
  pub cosine: f32,
  pub max_abs: f32,
  pub score_max_abs: f32,
}

impl MultiVectorTolerance {
  /// F32 model against the fp32 reference, on the processor.
  pub const F32_CPU: MultiVectorTolerance = MultiVectorTolerance {
    cosine: 0.9999,
    max_abs: 1e-4,
    score_max_abs: 1e-3,
  };
  /// F32 model against the fp32 reference, on the accelerator.
  pub const F32_ACCEL: MultiVectorTolerance = MultiVectorTolerance {
    cosine: 0.999,
    max_abs: 1e-2,
    score_max_abs: 1e-2,
  };
  /// F16 or BF16 model against the fp32 reference, on any device. `score_max_abs` is measured, not provisional:
  /// `late_interaction_scores_match_the_reference` across every F16 module that computes for real —
  /// `colbertv2`/`answerai_colbert_small` on both devices, `jina_colbert_v2` on Metal (its own CPU module was not
  /// measured here, for cost: 109s against the ~9s the other two take) — tops out at 4.575014e-2
  /// (`colbertv2_f16` on the processor); the other five range from 8.640766e-3 to 4.204750e-2. `1e-1`, roughly
  /// double the worst of those seven, not the worst figure itself: one held-out module and only nine fixtures
  /// per run leave room a slightly wider ceiling accounts for without hiding a real regression the way `5e-1`
  /// (five to fifty times the actual figures) would have.
  pub const HALF: MultiVectorTolerance = MultiVectorTolerance {
    cosine: 0.998,
    max_abs: 5e-2,
    score_max_abs: 1e-1,
  };
  /// BF16 model against the fp32 reference, on the accelerator — the only device this column ever runs on.
  /// `score_max_abs` is measured the same way `HALF`'s own is: `colbertv2_bf16`/`answerai_colbert_small_bf16`/
  /// `jina_colbert_v2_bf16`, all on Metal, top out at 1.848698e-1 (`answerai_colbert_small_bf16`); the other two
  /// are 6.831264e-2 and 9.358597e-2. Consistently wider than `HALF`'s own three figures on the identical
  /// checkpoints, matching BF16's coarser mantissa — `4e-1`, again roughly double the worst measured rather than
  /// equal to it, not the unchanged `5e-1` every dtype shared before any run existed to check it against.
  pub const BF16: MultiVectorTolerance = MultiVectorTolerance {
    cosine: 0.995,
    max_abs: 5e-2,
    score_max_abs: 4e-1,
  };
}

/// Mirrors `dense::tolerance_for_dtype`/`sparse::sparse_tolerance_for_dtype`: a BF16 model always uses the BF16
/// column; every other half-precision run uses HALF; F32 against fp32 gets the CPU or accelerator column.
pub fn multi_vector_tolerance_for_dtype(
  device: &Device,
  model_dtype: DType,
  reference_dtype: &str,
) -> MultiVectorTolerance {
  if model_dtype == DType::BF16 {
    MultiVectorTolerance::BF16
  } else if model_dtype != DType::F32 || reference_dtype != "float32" {
    MultiVectorTolerance::HALF
  } else if device.is_cpu() {
    MultiVectorTolerance::F32_CPU
  } else {
    MultiVectorTolerance::F32_ACCEL
  }
}
