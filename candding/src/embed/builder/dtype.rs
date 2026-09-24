//! The two dtype decisions `TextEmbeddingBuilder::build` makes before it loads a single weight: what dtype a
//! request resolves to, and whether the resolved dtype is one this checkpoint can actually run. Split out of
//! `builder.rs` once wiring the per-device axis through the second function pushed that file at the house
//! 300-line cap; nothing about `resolve_dtype`'s own behavior changed in the move.

use candle_core::DType;
use candle_core::Device;

use crate::error::CanddingError;
use crate::error::Result;
use crate::registry::DtypeBackendSupport;
use crate::registry::Support;

/// A catalog entry marks a dtype `Unsupported` on every device when the model's own numbers do not survive it, as
/// EmbeddingGemma's residual stream does not survive f16 regardless of which device runs the matmul; loading it
/// anyway would hand back NaN vectors instead of an error. `dtype_backends`'s own row is `Unsupported` on every
/// device in exactly this case, so `row.metal == Unsupported` (metal's own cell only ever reads that way when the
/// dtype is unsupported everywhere — `DtypeBackendSupport::derive`'s own doc explains why) is what tells this
/// refusal from the device-specific one below without a second, redundant lookup of the flat status this row
/// already carries.
///
/// The device-specific refusal is the same hazard on the CPU alone, which the old flat `DtypeSupport` could not
/// express because it was per dtype while `Support` was per device. candle's CPU f16 matmul accumulates in f16
/// where the Metal path does not, and an entry whose F16 passes on the accelerator and not on the CPU marks only
/// its `cpu` cell `Unsupported`: two jina-embeddings-v2 checkpoints, which return NaN there, and Qwen3-Embedding
/// 0.6B and 4B, whose vectors drift below the F16 column there (each entry's own doc has the measurement).
/// Refusing f16 everywhere for them would refuse the Metal runs that work. The message says only that the dtype
/// is accelerator-only, as the sparse, multi-vector and rerank builders' do, since the reason differs by entry.
pub(crate) fn reject_unsupported_dtype(
  model: &str,
  dtype: DType,
  dtype_backends: DtypeBackendSupport,
  device: &Device,
) -> Result<()> {
  let row = dtype_backends.row(dtype);
  if row.metal == Support::Unsupported {
    return Err(CanddingError::UnsupportedDtype {
      model: model.to_string(),
      dtype: dtype.as_str().to_string(),
    });
  }
  if device.is_cpu() && row.cpu == Support::Unsupported {
    return Err(CanddingError::UnsupportedOnDevice {
      model: model.to_string(),
      device: "cpu".to_string(),
      op: format!(
        "{} matmul for this checkpoint (it is accelerator-only there)",
        dtype.as_str()
      ),
    });
  }
  Ok(())
}

/// BF16 has no CPU matmul in candle: an explicit request fails, a descriptor default falls back to F32.
pub(crate) fn resolve_dtype(
  model: &str,
  requested: Option<DType>,
  default: DType,
  device: &Device,
) -> Result<DType> {
  let dtype = match requested {
    Some(DType::BF16) if device.is_cpu() => {
      return Err(CanddingError::UnsupportedOnDevice {
        model: model.to_string(),
        device: "cpu".to_string(),
        op: "bf16 matmul".to_string(),
      });
    }
    Some(dtype) => dtype,
    None if default == DType::BF16 && device.is_cpu() => {
      tracing::warn!(
        model,
        "default dtype bf16 has no cpu matmul in candle; loading f32 instead"
      );
      DType::F32
    }
    None => default,
  };
  if dtype == DType::F16 && device.is_cpu() {
    tracing::warn!(
      model,
      "f16 on cpu runs through candle's software f16 matmul, which accumulates in f16: slow and less precise than f32"
    );
  }
  Ok(dtype)
}

#[cfg(test)]
mod tests;
