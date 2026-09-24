//! `RerankTolerance` and the ceiling each golden rerank run is held to. A reranker's whole output is one number
//! per pair, so the only comparison is the absolute difference between candding's score and the reference's,
//! over every one of the 81 pairs; a scalar has no direction for a cosine column to compare.
//!
//! **F32** is one global column, `1e-4`, on the processor and on the accelerator alike. Every checkpoint's
//! measured worst pair sits well under it (`.superpowers/sdd/rerank-worst-pair/{cpu,metal}-<module>.txt`):
//!
//! | checkpoint | CPU | Metal |
//! |---|---|---|
//! | `cross-encoder/ms-marco-MiniLM-L6-v2` | `5.722046e-6` at `[3][7]` | `3.8146973e-6` at `[7][8]` |
//! | `jinaai/jina-reranker-v1-tiny-en` | `1.66893e-6` at `[3][5]` | `1.9073486e-6` at `[3][5]` |
//! | `BAAI/bge-reranker-base` | `2.9325485e-5` at `[3][6]` | `2.2888184e-5` at `[1][0]` |
//! | `BAAI/bge-reranker-v2-m3` | `2.4318695e-5` at `[1][0]` | `2.002716e-5` at `[1][0]` |
//!
//! `1e-4` is the crate's dense full-precision bar. The column once stood at `8e-2`, which hid a wrong ALiBi
//! slope formula for `jinaai/jina-reranker-v1-tiny-en` (`.superpowers/sdd/jina-bert-narrow-head-report.md`).
//!
//! **F16 and BF16** have no global column. A checkpoint's ceiling at a half dtype is `HALF_PRECISION_FACTOR`
//! times the reference's own worst deviation from its own float32 matrix at that dtype, the larger of its CPU
//! and MPS runs. `scripts/gen_reference.py --rerank` measures those deviations when it writes the fixture, on
//! the same 81 pairs through the same path as the float32 matrix, and records them as `rerank_meta.json`'s
//! `half_precision_max_abs`; this file reads them from there and types none of them in.
//!
//! A global column does not fit this output because a reranker's score is an unnormalized number whose scale and
//! half-precision sensitivity belong to the checkpoint. PyTorch's own BF16 deviation on identical pairs runs from
//! `2.2495568e-2` (`jinaai/jina-reranker-v1-tiny-en`, MPS) to `8.769848e-1` (`BAAI/bge-reranker-base`, MPS).
//! The shared `5e-1` this rule replaced passed `BAAI/bge-reranker-v2-m3`'s CPU F16 at a worst pair of `0.409`,
//! 28 times the reference's own worst F16 deviation for it, and failed `BAAI/bge-reranker-base`'s Metal BF16 at
//! `0.650`, below the reference's own `0.877`. The factor 2 is the multi-vector columns' "roughly double"; every
//! rerank status comes out the same for any factor from 1.16 to 3.68, the span between candle's largest ratio to
//! the reference on Metal (`1.153`, ms-marco F16) and its smallest on the processor at F16 (`3.684`, jina).

use candding::Device;
use candle_core::DType;
use serde::Deserialize;

use super::RerankMeta;

/// What every F16 and BF16 ceiling multiplies the reference's own worst deviation by.
pub const HALF_PRECISION_FACTOR: f32 = 2.0;

pub struct RerankTolerance {
  pub max_abs: f32,
}

impl RerankTolerance {
  /// F32 against the float32 reference, on the processor.
  pub const F32_CPU: RerankTolerance = RerankTolerance { max_abs: 1e-4 };
  /// F32 against the float32 reference, on the accelerator: the same ceiling, which every checkpoint's Metal
  /// worst pair clears as its processor one does.
  pub const F32_ACCEL: RerankTolerance = RerankTolerance { max_abs: 1e-4 };

  /// `HALF_PRECISION_FACTOR` times the larger device figure the reference recorded for one half dtype.
  pub fn half_precision(reference: DeviceMaxAbs) -> RerankTolerance {
    RerankTolerance {
      max_abs: HALF_PRECISION_FACTOR * reference.larger(),
    }
  }
}

/// `rerank_meta.json`'s `half_precision_max_abs`: the reference's own deviation at each half dtype.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
pub struct HalfPrecisionMaxAbs {
  pub float16: DeviceMaxAbs,
  pub bfloat16: DeviceMaxAbs,
}

/// The reference's max absolute difference from its own float32 matrix at one half dtype, per device it ran on.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
pub struct DeviceMaxAbs {
  pub cpu: f32,
  /// `null` when the generating machine had no MPS. The key itself is required, so a fixture that omits it
  /// fails to load instead of silently reading as a machine without MPS.
  #[serde(deserialize_with = "Option::deserialize")]
  pub mps: Option<f32>,
}

impl DeviceMaxAbs {
  /// The larger of the CPU and MPS figures, or the CPU figure alone when MPS was unavailable.
  pub fn larger(self) -> f32 {
    self.mps.map_or(self.cpu, |mps| self.cpu.max(mps))
  }
}

/// The ceiling one golden run is held to: F16 and BF16 each derive theirs from the fixture's own figure for that
/// dtype, and F32 takes the global column for the device it runs on.
pub fn rerank_tolerance_for_dtype(
  device: &Device,
  model_dtype: DType,
  meta: &RerankMeta,
) -> RerankTolerance {
  match model_dtype {
    DType::F16 => RerankTolerance::half_precision(meta.half_precision_max_abs.float16),
    DType::BF16 => RerankTolerance::half_precision(meta.half_precision_max_abs.bfloat16),
    DType::F32 if device.is_cpu() => RerankTolerance::F32_CPU,
    DType::F32 => RerankTolerance::F32_ACCEL,
    other => panic!("{}: no rerank tolerance for {other:?}", meta.model_id),
  }
}

#[cfg(test)]
mod tests;
