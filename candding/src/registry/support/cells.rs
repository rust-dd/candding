//! Cells a run decided that `DtypeBackendSupport::derive` cannot state. The derivation holds one status per device
//! across every dtype and one per dtype across every device, so a run that settles a single cell, such as one
//! device's F32 verified while another device's F32 stays unrun, or one device's F32 refused while another device's
//! F32 run is pending, needs that cell stated as entry data. An entry lists such cells as `CellException`s, which
//! `DtypeBackendSupport::with_exceptions` writes over the derived rows.

use candle_core::DType;
use candle_core::Device;

use super::BackendSupport;
use super::DtypeBackendSupport;
use super::Support;

/// A compute backend: the device axis of every support row, and the backend a device error or refusal names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Backend {
  Cpu,
  Metal,
  Cuda,
}

impl Backend {
  /// The backend a runtime device computes on: `BackendSupport::for_device` reads this field.
  pub(crate) fn of(device: &Device) -> Self {
    if device.is_cpu() {
      Backend::Cpu
    } else if device.is_metal() {
      Backend::Metal
    } else {
      Backend::Cuda
    }
  }

  /// The name errors and `describe` print for the backend.
  pub(crate) fn name(self) -> &'static str {
    match self {
      Backend::Cpu => "cpu",
      Backend::Metal => "metal",
      Backend::Cuda => "cuda",
    }
  }
}

impl BackendSupport {
  /// The cell of one backend.
  pub(crate) fn get(&self, backend: Backend) -> Support {
    match backend {
      Backend::Cpu => self.cpu,
      Backend::Metal => self.metal,
      Backend::Cuda => self.cuda,
    }
  }
}

/// One cell a run decided, recorded where the derivation's rules cannot reach it: `status` for `dtype` on
/// `backend`. By convention `reason` names the run that decided it and where its output is; a reviewer checks that,
/// since `registry::rerank::tests::cells::every_cell_exception_takes_effect` only requires a reason that is not blank.
/// That test also requires `status` to be `Untested`, `Unsupported` or `Pending`, on the processor or Metal, never
/// `Verified`, `NotApplicable` or a CUDA cell, and different from what the derivation alone gives, so an exception
/// that restates the rules is refused as dead data; and it refuses a processor refusal that listing the dtype in
/// `accel_only_dtypes` gives, so that fact has one home.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CellException {
  pub dtype: DType,
  pub backend: Backend,
  pub status: Support,
  pub reason: &'static str,
}

impl DtypeBackendSupport {
  /// The rows with each exception's cell replaced by its status, applied after `derive`, so an exception decides its
  /// one cell and nothing else. The last exception for a cell wins; the registry tests refuse two for one cell.
  pub(crate) fn with_exceptions(mut self, exceptions: &[CellException]) -> Self {
    for exception in exceptions {
      let row = match exception.dtype {
        DType::F16 => &mut self.f16,
        DType::BF16 => &mut self.bf16,
        _ => &mut self.f32,
      };
      let cell = match exception.backend {
        Backend::Cpu => &mut row.cpu,
        Backend::Metal => &mut row.metal,
        Backend::Cuda => &mut row.cuda,
      };
      *cell = exception.status;
    }
    self
  }
}
