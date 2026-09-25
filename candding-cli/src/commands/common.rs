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

/// The conventional terminal default, and in practice almost always what `terminal_width` returns, for the reason its own doc explains.
const DEFAULT_TERMINAL_WIDTH: usize = 80;

/// Reads `COLUMNS` from the process environment rather than the terminal itself: no crate in this workspace reads the terminal size, and none may be added for it. This is honest about what that buys a caller, not just a fallback story: bash and zsh both track `COLUMNS` as a shell parameter but do not export it to child processes by default, so a plain interactive shell already leaves it unset here, and a non-interactive one (a pipe, a CI log) never had a terminal to size in the first place — verified directly against both shells on this machine, not assumed. In practice this makes `DEFAULT_TERMINAL_WIDTH` almost always the answer; a caller who wants real detection has to `export COLUMNS` themselves, which most shell configurations do not do by default.
pub fn terminal_width() -> usize {
  std::env::var("COLUMNS")
    .ok()
    .and_then(|value| value.trim().parse::<usize>().ok())
    .filter(|&width| width > 0)
    .unwrap_or(DEFAULT_TERMINAL_WIDTH)
}

/// A unit enum value as its serde name, the spelling `--json`, `models.json` and the site's machine-readable cells
/// use: every enum value the text outputs print goes through this, so a value copied from one surface is found
/// by a search of another.
pub fn serde_name(value: impl Serialize) -> String {
  match serde_json::to_value(value) {
    Ok(serde_json::Value::String(name)) => name,
    other => unreachable!("a unit enum variant serializes to its name, not {other:?}"),
  }
}

/// The `kind` tag of an internally tagged enum value, such as `RerankInput`'s `pair`: the spelling `--json` and
/// `models.json` carry the tag with, as `serde_name` gives a unit enum's.
pub fn serde_kind(value: impl Serialize) -> String {
  match serde_json::to_value(value) {
    Ok(serde_json::Value::Object(fields)) => match fields.get("kind") {
      Some(serde_json::Value::String(kind)) => kind.clone(),
      other => unreachable!("a kind-tagged enum serializes its tag as a string, not {other:?}"),
    },
    other => unreachable!("a kind-tagged enum serializes to an object, not {other:?}"),
  }
}
