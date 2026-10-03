//! `score_max_abs` bounds a whole MaxSim score, where per-row noise under `max_abs` accumulates over a query's rows.

use candding::Device;
use candle_core::DType;

pub struct MultiVectorTolerance {
  pub cosine: f32,
  pub max_abs: f32,
  pub score_max_abs: f32,
}

impl MultiVectorTolerance {
  pub const F32_CPU: MultiVectorTolerance = MultiVectorTolerance {
    cosine: 0.9999,
    max_abs: 1e-4,
    score_max_abs: 1e-3,
  };
  pub const F32_ACCEL: MultiVectorTolerance = MultiVectorTolerance {
    cosine: 0.999,
    max_abs: 1e-2,
    score_max_abs: 1e-2,
  };
  /// `score_max_abs` is about double the worst measured score error, 4.575014e-2 (`colbertv2_f16` on the processor).
  pub const HALF: MultiVectorTolerance = MultiVectorTolerance {
    cosine: 0.998,
    max_abs: 5e-2,
    score_max_abs: 1e-1,
  };
  /// `score_max_abs` is about double the worst measured score error, 1.848698e-1 (`answerai_colbert_small_bf16`).
  pub const BF16: MultiVectorTolerance = MultiVectorTolerance {
    cosine: 0.995,
    max_abs: 5e-2,
    score_max_abs: 4e-1,
  };
}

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
