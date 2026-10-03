use candding::Device;
use candle_core::DType;

pub struct SparseTolerance {
  pub jaccard: f32,
  pub cosine: f32,
  pub max_abs: f32,
}

impl SparseTolerance {
  /// Never loosened to fit a run: a dtype that misses it gets a measured status instead.
  pub const F32_CPU: SparseTolerance = SparseTolerance {
    jaccard: 1.0,
    cosine: 0.9999,
    max_abs: 1e-4,
  };
  pub const F32_ACCEL: SparseTolerance = SparseTolerance {
    jaccard: 1.0,
    cosine: 0.9999,
    max_abs: 1e-4,
  };
  /// Sits under SPLADE's own f16 drift in sentence-transformers (cosine 0.999990 to 1.0, Jaccard 0.963 to 1.0).
  pub const F16_CPU: SparseTolerance = SparseTolerance {
    jaccard: 0.95,
    cosine: 0.999,
    max_abs: 5e-3,
  };
  pub const F16_ACCEL: SparseTolerance = SparseTolerance {
    jaccard: 0.95,
    cosine: 0.999,
    max_abs: 5e-3,
  };
  /// SPLADE's own bf16 run reaches Jaccard 0.926; never reached here, as candle has no CPU BF16 matmul.
  pub const BF16_CPU: SparseTolerance = SparseTolerance {
    jaccard: 0.90,
    cosine: 0.999,
    max_abs: 5e-2,
  };
  /// bge-m3's Metal BF16 run clears it at worst 3.44e-2; SPLADE's misses at 5.17e-2, so its BF16 stays `Unsupported`.
  pub const BF16_ACCEL: SparseTolerance = SparseTolerance {
    jaccard: 0.90,
    cosine: 0.999,
    max_abs: 5e-2,
  };
}

/// Never keyed on the reference's dtype: every sparse reference is generated at f32.
pub fn sparse_tolerance_for_dtype(device: &Device, dtype: DType) -> SparseTolerance {
  match (dtype, device.is_cpu()) {
    (DType::F16, true) => SparseTolerance::F16_CPU,
    (DType::F16, false) => SparseTolerance::F16_ACCEL,
    (DType::BF16, true) => SparseTolerance::BF16_CPU,
    (DType::BF16, false) => SparseTolerance::BF16_ACCEL,
    (_, true) => SparseTolerance::F32_CPU,
    (_, false) => SparseTolerance::F32_ACCEL,
  }
}
