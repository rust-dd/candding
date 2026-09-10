//! Weight loading that casts on the CPU before a tensor reaches the device.
//!
//! candle's `VarBuilder::from_mmaped_safetensors` casts on the device and its Metal allocator keeps the dropped
//! source buffers resident, so a BF16 checkpoint loaded as F32 wires both copies; past about 15 GB the outputs
//! silently turn to zeros. Casting on the CPU moves exactly one copy per tensor to the device.

use std::path::PathBuf;

use candle_core::DType;
use candle_core::Device;
use candle_core::Result;
use candle_core::Shape;
use candle_core::Tensor;
use candle_core::safetensors::MmapedSafetensors;
use candle_nn::Init;
use candle_nn::VarBuilder;
use candle_nn::var_builder::SimpleBackend;

struct CastOnCpu(MmapedSafetensors);

impl SimpleBackend for CastOnCpu {
  fn get(&self, s: Shape, name: &str, _: Init, dtype: DType, dev: &Device) -> Result<Tensor> {
    let tensor = self.get_unchecked(name, dtype, dev)?;
    if tensor.shape() != &s {
      candle_core::bail!(
        "shape mismatch for {name}: got {:?}, expected {:?}",
        tensor.shape(),
        s
      );
    }
    Ok(tensor)
  }

  fn get_unchecked(&self, name: &str, dtype: DType, dev: &Device) -> Result<Tensor> {
    self
      .0
      .load(name, &Device::Cpu)?
      .to_dtype(dtype)?
      .to_device(dev)
  }

  fn contains_tensor(&self, name: &str) -> bool {
    self.0.get(name).is_ok()
  }
}

/// A `VarBuilder` over one or more safetensors files whose tensors are cast to `dtype` on the CPU.
///
/// # Safety
/// The files are memory-mapped; they must not change while the builder or any tensor loaded from it lives.
pub unsafe fn var_builder(
  files: &[PathBuf],
  dtype: DType,
  device: &Device,
) -> Result<VarBuilder<'static>> {
  let mmaped = unsafe { MmapedSafetensors::multi(files)? };
  Ok(VarBuilder::from_backend(
    Box::new(CastOnCpu(mmaped)),
    dtype,
    device.clone(),
  ))
}

#[cfg(test)]
mod tests {
  use std::collections::HashMap;

  use candle_core::Device;
  use candle_core::Tensor;
  use tempfile::tempdir;

  use super::*;

  #[test]
  fn casts_on_cpu_and_checks_shape() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("model.safetensors");
    let a = Tensor::new(&[1.5f32, -2.0], &Device::Cpu).unwrap();
    let w = Tensor::new(&[[1f32, 2.0, 3.0], [4f32, 5.0, 6.0]], &Device::Cpu).unwrap();
    candle_core::safetensors::save(
      &HashMap::from([("a".to_string(), a), ("w".to_string(), w)]),
      &path,
    )
    .unwrap();

    let vb = unsafe { var_builder(&[path], DType::F16, &Device::Cpu).unwrap() };
    assert!(vb.contains_tensor("a"));
    assert!(!vb.contains_tensor("nope"));

    let got = vb.get(2, "a").unwrap();
    assert_eq!(got.dtype(), DType::F16);
    assert_eq!(
      got.to_dtype(DType::F32).unwrap().to_vec1::<f32>().unwrap(),
      vec![1.5, -2.0]
    );

    assert!(vb.get((2, 3), "w").is_ok());
    assert!(vb.get((3, 2), "w").is_err());
  }
}
