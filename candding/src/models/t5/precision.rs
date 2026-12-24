use std::path::Path;

use candle_core::DType;

use crate::error::Result;
use crate::weights::size;

/// Transformers' T5 loader keeps `wo` in F32 when F16 is requested. Its output starts an F32 residual stream.
pub(super) fn ff_output_dtype(dtype: DType) -> DType {
  if dtype == DType::F16 {
    DType::F32
  } else {
    dtype
  }
}

pub(crate) fn resident_bytes(path: &Path, dtype: DType) -> Result<u64> {
  size::mixed_bytes(path, |name| {
    if name.ends_with("DenseReluDense.wo.weight") {
      ff_output_dtype(dtype)
    } else if name.ends_with("SelfAttention.relative_attention_bias.weight") {
      DType::F32
    } else {
      dtype
    }
  })
}
