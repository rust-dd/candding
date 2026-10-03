//! Rerank ceilings: F32 at `1e-4` on every device, and a half dtype at `HALF_PRECISION_FACTOR` times the reference's
//! own worst deviation from `rerank_meta.json`, because an unnormalized score's half-precision error is per checkpoint.

use std::collections::BTreeMap;

use candding::Device;
use candle_core::DType;
use serde::Deserialize;

use super::RerankMeta;

const DEVICES: [&str; 2] = ["cpu", "mps"];

pub const HALF_PRECISION_FACTOR: f32 = 2.0;

pub struct RerankTolerance {
  pub max_abs: f32,
}

impl RerankTolerance {
  pub const F32_CPU: RerankTolerance = RerankTolerance { max_abs: 1e-4 };
  pub const F32_ACCEL: RerankTolerance = RerankTolerance { max_abs: 1e-4 };

  pub fn half_precision(reference: &DeviceMaxAbs) -> RerankTolerance {
    RerankTolerance {
      max_abs: HALF_PRECISION_FACTOR * reference.larger(),
    }
  }
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct HalfPrecisionMaxAbs {
  pub float16: DeviceMaxAbs,
  pub bfloat16: DeviceMaxAbs,
}

/// Parsing refuses a `null` figure without a reason in `absent`, so every ceiling derives from at least one real run.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(try_from = "RawDeviceMaxAbs")]
pub struct DeviceMaxAbs {
  pub cpu: Option<f32>,
  pub mps: Option<f32>,
  /// Why each `null` device has no figure, keyed by device.
  pub absent: BTreeMap<String, String>,
}

/// Both device keys are required, so an omitted one fails to load instead of reading as a device that never ran.
#[derive(Deserialize)]
struct RawDeviceMaxAbs {
  #[serde(deserialize_with = "Option::deserialize")]
  cpu: Option<f32>,
  #[serde(deserialize_with = "Option::deserialize")]
  mps: Option<f32>,
  #[serde(default)]
  absent: BTreeMap<String, String>,
}

impl TryFrom<RawDeviceMaxAbs> for DeviceMaxAbs {
  type Error = String;

  fn try_from(raw: RawDeviceMaxAbs) -> Result<Self, String> {
    if let Some(device) = raw.absent.keys().find(|d| !DEVICES.contains(&d.as_str())) {
      return Err(format!(
        "`absent` names {device:?}, which is not one of {DEVICES:?}"
      ));
    }
    for (device, figure) in [("cpu", raw.cpu), ("mps", raw.mps)] {
      let reason = raw
        .absent
        .get(device)
        .filter(|reason| !reason.trim().is_empty());
      match (figure, reason) {
        (Some(_), Some(_)) => {
          return Err(format!(
            "{device} has a figure and a reason for its absence"
          ));
        }
        (None, None) => {
          return Err(format!(
            "{device} is null with no reason for its absence in `absent`"
          ));
        }
        _ => {}
      }
    }
    if raw.cpu.is_none() && raw.mps.is_none() {
      return Err("no device has a figure, so there is no ceiling to derive".to_string());
    }
    Ok(Self {
      cpu: raw.cpu,
      mps: raw.mps,
      absent: raw.absent,
    })
  }
}

impl DeviceMaxAbs {
  pub fn larger(&self) -> f32 {
    self
      .cpu
      .into_iter()
      .chain(self.mps)
      .reduce(f32::max)
      .expect("parsing refuses a half-precision figure with no device")
  }
}

pub fn rerank_tolerance_for_dtype(
  device: &Device,
  model_dtype: DType,
  meta: &RerankMeta,
) -> RerankTolerance {
  match model_dtype {
    DType::F16 => RerankTolerance::half_precision(&meta.half_precision_max_abs.float16),
    DType::BF16 => RerankTolerance::half_precision(&meta.half_precision_max_abs.bfloat16),
    DType::F32 if device.is_cpu() => RerankTolerance::F32_CPU,
    DType::F32 => RerankTolerance::F32_ACCEL,
    other => panic!("{}: no rerank tolerance for {other:?}", meta.model_id),
  }
}

#[cfg(test)]
mod tests;
