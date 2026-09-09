//! Compute device selection.

use candle_core::Device;
use candle_core::utils::cuda_is_available;
use candle_core::utils::metal_is_available;

use crate::error::CanddingError;
use crate::error::Result;

/// Metal first, then CUDA, then CPU, depending on compiled features.
pub fn auto() -> Result<Device> {
  if metal_is_available() {
    return metal(0);
  }
  if cuda_is_available() {
    return cuda(0);
  }
  Ok(Device::Cpu)
}

pub fn cpu() -> Device {
  Device::Cpu
}

pub fn metal(ordinal: usize) -> Result<Device> {
  Device::new_metal(ordinal).map_err(|e| CanddingError::Device(e.to_string()))
}

pub fn cuda(ordinal: usize) -> Result<Device> {
  Device::new_cuda(ordinal).map_err(|e| CanddingError::Device(e.to_string()))
}

/// Short backend name used in errors and the CLI.
pub fn describe(device: &Device) -> &'static str {
  match device {
    Device::Cpu => "cpu",
    Device::Metal(_) => "metal",
    Device::Cuda(_) => "cuda",
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn auto_matches_compiled_features() {
    let device = auto().unwrap();
    let expected = if cfg!(feature = "metal") {
      "metal"
    } else if cfg!(feature = "cuda") {
      "cuda"
    } else {
      "cpu"
    };
    assert_eq!(describe(&device), expected);
  }

  #[test]
  fn cpu_is_cpu() {
    assert_eq!(describe(&cpu()), "cpu");
  }
}
