use candle_core::Device;

use super::*;

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn the_cpu_has_a_figure_on_the_supported_platforms() {
  let available = available_bytes(&Device::Cpu).expect("a figure for the cpu");
  assert!(available > 0);
}

/// The `metal` unit tests run serialized, since an allocation elsewhere would move the figure.
#[cfg(feature = "metal")]
#[test]
fn metal_subtracts_what_the_device_already_holds() {
  let device = crate::device::metal(0).unwrap();
  let before = available_bytes(&device).unwrap();
  let held = candle_core::Tensor::zeros(16 << 20, candle_core::DType::F32, &device).unwrap();
  let after = available_bytes(&device).unwrap();
  assert!(
    before.saturating_sub(after) >= 64 << 20,
    "{before} then {after}"
  );
  drop(held);
}
