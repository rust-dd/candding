use anyhow::Result;
use candding::DType;
use candding::Device;
use candding::device;

use crate::cli::DeviceArg;
use crate::cli::DtypeArg;

pub fn device_from(arg: DeviceArg) -> Result<Device> {
  Ok(match arg {
    DeviceArg::Auto => device::auto()?,
    DeviceArg::Cpu => device::cpu(),
    DeviceArg::Metal => device::metal(0)?,
    DeviceArg::Cuda => device::cuda(0)?,
  })
}

pub fn dtype_from(arg: DtypeArg) -> DType {
  match arg {
    DtypeArg::F32 => DType::F32,
    DtypeArg::F16 => DType::F16,
    DtypeArg::Bf16 => DType::BF16,
  }
}
