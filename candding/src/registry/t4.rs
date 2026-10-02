//! What `cuda.yml` run 37064946550 left on an NVIDIA T4 for the entries CI tests: their F32 and F16 passed there.

use candle_core::DType;

use super::Backend;
use super::CellException;
use super::Support;

/// Their CUDA BF16 stays untested: candle-kernels builds its BF16 kernels for sm_80 and newer only.
pub(crate) const T4_BF16_UNTESTED: &[CellException] = &[CellException {
  dtype: DType::BF16,
  backend: Backend::Cuda,
  status: Support::Untested,
  reason: "cuda.yml run 37064946550 on a T4: candle-kernels builds no BF16 kernels below sm_80, and the T4 is sm_75",
}];
