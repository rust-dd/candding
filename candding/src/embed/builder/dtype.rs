//! The two dtype decisions `TextEmbeddingBuilder::build` makes before loading a weight: resolve, then refuse.

use candle_core::DType;
use candle_core::Device;

use crate::error::CanddingError;
use crate::error::Result;
use crate::registry::Backend;
use crate::registry::DtypeBackendSupport;
use crate::registry::Support;

/// Refuses a dtype the entry marks `Unsupported` on every device (EmbeddingGemma's f16 overflows to NaN), and one
/// refused on the CPU alone, where candle's CPU f16 matmul fails entries that pass on Metal.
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
      dtype,
    });
  }
  if device.is_cpu() && row.cpu == Support::Unsupported {
    return Err(CanddingError::UnsupportedOnDevice {
      model: model.to_string(),
      backend: Backend::Cpu,
      dtype,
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
        backend: Backend::Cpu,
        dtype: DType::BF16,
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
