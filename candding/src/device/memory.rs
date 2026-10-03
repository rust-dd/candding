//! What a device has available for a model's weights, the budget every builder checks them against.

#[cfg(any(target_os = "linux", test))]
mod meminfo;
#[cfg(target_os = "macos")]
mod vm_statistics;

use candle_core::Device;

/// `None` where this platform or build gives no figure, which the builders read as no limit.
pub(crate) fn available_bytes(device: &Device) -> Option<u64> {
  match device {
    Device::Cpu => system(),
    Device::Metal(metal) => metal_working_set(metal),
    Device::Cuda(cuda) => cuda_free(cuda),
  }
}

/// Apple's estimate of what the GPU can hold without hurting its performance, less what this process holds.
#[cfg(feature = "metal")]
fn metal_working_set(device: &candle_core::MetalDevice) -> Option<u64> {
  let raw = device.metal_device();
  let budget = raw.recommended_max_working_set_size() as u64;
  Some(budget.saturating_sub(raw.current_allocated_size() as u64))
}

#[cfg(not(feature = "metal"))]
fn metal_working_set(_: &candle_core::MetalDevice) -> Option<u64> {
  None
}

#[cfg(feature = "cuda")]
fn cuda_free(device: &candle_core::CudaDevice) -> Option<u64> {
  let (free, _total) = device.cuda_stream().context().mem_get_info().ok()?;
  Some(free as u64)
}

#[cfg(not(feature = "cuda"))]
fn cuda_free(_: &candle_core::CudaDevice) -> Option<u64> {
  None
}

#[cfg(target_os = "macos")]
fn system() -> Option<u64> {
  vm_statistics::available_bytes()
}

#[cfg(target_os = "linux")]
fn system() -> Option<u64> {
  meminfo::mem_available(&std::fs::read_to_string("/proc/meminfo").ok()?)
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn system() -> Option<u64> {
  None
}

#[cfg(test)]
mod tests;
