use std::path::PathBuf;

use candle_core::DType;
use candle_core::Device;

use crate::Result;
use crate::embed::fit;
use crate::weights::size;

/// The merged v1.3 vision tower and projections contain 415.95M parameters.
pub(super) const MIXED_EXTRA_GB: f32 = 0.832;

pub(super) fn compute_dtype(device: &Device, weights: DType) -> DType {
  if device.is_cpu() && weights == DType::F16 {
    DType::F32
  } else {
    weights
  }
}

pub(super) fn check_files(
  id: &str,
  device: &Device,
  files: &[PathBuf],
  storage: DType,
  compute: DType,
) -> Result<()> {
  if storage == compute {
    return fit::check_files(id, device, &fit::at(files, storage));
  }
  let mut total = 0u64;
  for file in files {
    let bytes = size::mixed_bytes(file, |name| {
      if name.starts_with("model.language_model.") {
        storage
      } else {
        compute
      }
    })?;
    total = total.saturating_add(bytes);
  }
  fit::check(id, device, total)
}
