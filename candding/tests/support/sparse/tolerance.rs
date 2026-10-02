//! `SparseTolerance` and the column it selects. Split out of `sparse/mod.rs` once the device axis added a
//! processor and an accelerator form to every dtype column, doubling the const count from three to six and
//! pushing the file toward the house 300-line cap; this module holds nothing but the tolerance table itself, the
//! same reason `sparse/tests.rs` holds nothing but tests.

use candding::Device;
use candle_core::DType;

pub struct SparseTolerance {
  pub jaccard: f32,
  pub cosine: f32,
  pub max_abs: f32,
}

impl SparseTolerance {
  /// F32 model against the fp32 reference, on the processor. A ruling floor: never loosened by a run, and a
  /// dtype that misses it gets a measured status instead of a passing test bent to fit it.
  pub const F32_CPU: SparseTolerance = SparseTolerance {
    jaccard: 1.0,
    cosine: 0.9999,
    max_abs: 1e-4,
  };
  /// F32 model against the fp32 reference, on the accelerator: the processor's floor, which SPLADE (worst 5.5e-5)
  /// and bge-m3 (worst 2.1e-6) clear there too.
  pub const F32_ACCEL: SparseTolerance = SparseTolerance {
    jaccard: 1.0,
    cosine: 0.9999,
    max_abs: 1e-4,
  };
  /// F16 model against the fp32 reference, on the processor; the floor sits under SPLADE's own f16 drift in
  /// sentence-transformers (cosine 0.999990 to 1.0, Jaccard 0.963 to 1.0).
  pub const F16_CPU: SparseTolerance = SparseTolerance {
    jaccard: 0.95,
    cosine: 0.999,
    max_abs: 5e-3,
  };
  /// F16 model against the fp32 reference, on the accelerator: bge-m3 clears every non-whitespace fixture at worst
  /// 1.2e-3, while SPLADE misses on two of nine (6.68e-3, 5.09e-3); the ceiling was not loosened for it.
  pub const F16_ACCEL: SparseTolerance = SparseTolerance {
    jaccard: 0.95,
    cosine: 0.999,
    max_abs: 5e-3,
  };
  /// BF16 model against the fp32 reference, on the processor. SPLADE's own bf16 run, through
  /// `sentence-transformers`' own `SparseEncoder` rather than candle, measured cosine 0.999904 to 0.999975 with
  /// Jaccard as low as 0.926 — eight mantissa bits move more logits across the threshold than eleven do. Never
  /// reached today: candle has no CPU BF16 matmul at all, for any model, so this form stays on the table for
  /// symmetry with the other two dtypes rather than for a run that will ever hit it.
  pub const BF16_CPU: SparseTolerance = SparseTolerance {
    jaccard: 0.90,
    cosine: 0.999,
    max_abs: 5e-2,
  };
  /// BF16 model against the fp32 reference, on the accelerator — the only device this column ever runs on.
  /// bge-m3's own Metal BF16 run clears all eight of its fixtures at worst 3.44e-2 (Jaccard 1.0, cosine
  /// ≥0.999645), under the same ceiling the processor form carries; SPLADE's own Metal BF16 run misses on
  /// `multilingual` at 5.17e-2 against the same 5e-2, which is why its BF16 stays `Unsupported` rather than
  /// joining bge-m3's `Verified`.
  pub const BF16_ACCEL: SparseTolerance = SparseTolerance {
    jaccard: 0.90,
    cosine: 0.999,
    max_abs: 5e-2,
  };
}

/// Which column applies, keyed on the model's compute dtype and the device; never on the reference's dtype, since
/// every sparse reference is generated once at f32.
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
