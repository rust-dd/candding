//! `MultiVectorTextEmbeddingBuilder::build`'s dtype refusal, split out of `multi_vector.rs` to keep that file
//! comfortably under the house 300-line cap the way `embed::sparse`'s own `build.rs` already does for its sibling.

use candle_core::DType;
use candle_core::Device;

use crate::error::CanddingError;
use crate::error::Result;
use crate::registry;
use crate::registry::DtypeSupport;
use crate::registry::Support;

/// The multi-vector counterpart of `embed::sparse::build::reject_unsupported_sparse_dtype`: a catalog entry
/// marks a dtype `Unsupported` when its own numbers do not survive it on any device, and
/// `MultiVectorEntry::accel_only_dtypes` marks the one combination neither `DtypeSupport` nor `Support` can say
/// on its own — a dtype this checkpoint computes correctly on an accelerator and not on the CPU.
pub(super) fn reject_unsupported_multi_vector_dtype(
  model: &str,
  dtype: DType,
  dtypes: DtypeSupport,
  device: &Device,
) -> Result<()> {
  if dtypes.status(dtype) == Support::Unsupported {
    return Err(CanddingError::UnsupportedDtype {
      model: model.to_string(),
      dtype: dtype.as_str().to_string(),
    });
  }
  if device.is_cpu() && registry::multi_vector::dtype_needs_accelerator(model, dtype) {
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
