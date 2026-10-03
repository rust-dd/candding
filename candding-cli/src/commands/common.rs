use anyhow::Result;
use candding::DType;
use candding::Device;
use candding::device;
use serde::Serialize;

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

const DEFAULT_TERMINAL_WIDTH: usize = 80;

/// Reads `COLUMNS`, which bash and zsh do not export by default; no dependency may detect the terminal size.
pub fn terminal_width() -> usize {
  std::env::var("COLUMNS")
    .ok()
    .and_then(|value| value.trim().parse::<usize>().ok())
    .filter(|&width| width > 0)
    .unwrap_or(DEFAULT_TERMINAL_WIDTH)
}

/// A unit enum value as its serde name, so text output spells values as `--json` and `models.json` do.
pub fn serde_name(value: impl Serialize) -> String {
  match serde_json::to_value(value) {
    Ok(serde_json::Value::String(name)) => name,
    other => unreachable!("a unit enum variant serializes to its name, not {other:?}"),
  }
}

/// The `kind` tag of an internally tagged enum value, such as `RerankInput`'s `pair`.
pub fn serde_kind(value: impl Serialize) -> String {
  match serde_json::to_value(value) {
    Ok(serde_json::Value::Object(fields)) => match fields.get("kind") {
      Some(serde_json::Value::String(kind)) => kind.clone(),
      other => unreachable!("a kind-tagged enum serializes its tag as a string, not {other:?}"),
    },
    other => unreachable!("a kind-tagged enum serializes to an object, not {other:?}"),
  }
}
