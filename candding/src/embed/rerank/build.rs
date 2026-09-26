//! The two decisions `TextCrossEncoderBuilder::build` makes from the descriptor alone, split out of `builder.rs` so
//! each has a test that needs no download: which conventions `models::load_rerank` builds the head from, and
//! whether the requested dtype runs on the device at all. `build` reaches a model only after `hub::resolve`, so a
//! convention hardcoded there, or a refusal skipped there, would otherwise pass every test that runs without
//! weights (`.superpowers/sdd/phase-5a-review.md`, I1).

use candle_core::DType;
use candle_core::Device;

use crate::error::CanddingError;
use crate::error::Result;
use crate::models::RerankConventions;
use crate::registry::Backend;
use crate::registry::BackendSupport;
use crate::registry::DtypeBackendSupport;
use crate::registry::Support;
use crate::registry::rerank::RerankDescriptor;

/// Copies the descriptor's head, score activation and ALiBi slope variant into the `RerankConventions`
/// `models::load_rerank` reads, the rerank counterpart of `embed::multi_vector::build::conventions_from_descriptor`.
pub(super) fn conventions_from_descriptor(descriptor: &RerankDescriptor) -> RerankConventions {
  RerankConventions {
    head: descriptor.head,
    score_activation: descriptor.score_activation,
    alibi_variant: descriptor.alibi_variant,
  }
}

/// The rerank counterpart of `embed::multi_vector::build::reject_unsupported_multi_vector_dtype` and
/// `embed::sparse::build::reject_unsupported_sparse_dtype`, reading the descriptor's own per-device row cell by cell:
/// a rerank entry's `cell_exceptions` can refuse one device's dtype while another device's run of the same dtype is
/// pending, so a refused Metal cell alone does not mean the dtype is refused everywhere, the way it does for a row the
/// derivation built on its own. A CPU-only `Unsupported` cell is a dtype this checkpoint computes correctly on an
/// accelerator and not on the CPU — every registered reranker's F16, whose CPU scores miss the checkpoint's
/// half-precision ceiling, and BF16, which candle cannot multiply on the CPU.
pub(super) fn reject_unsupported_rerank_dtype(
  model: &str,
  dtype: DType,
  dtype_backends: DtypeBackendSupport,
  device: &Device,
) -> Result<()> {
  refuse_on(model, dtype, dtype_backends.row(dtype), Backend::of(device))
}

/// `reject_unsupported_rerank_dtype`'s decision for one backend: `UnsupportedDtype` when every backend's cell reads
/// `Unsupported`, `UnsupportedOnDevice` when this backend's alone does. Split from the device so the default suite,
/// which builds no accelerator, checks the refusal on every backend.
fn refuse_on(model: &str, dtype: DType, row: BackendSupport, backend: Backend) -> Result<()> {
  let unsupported = |support: Support| support == Support::Unsupported;
  if unsupported(row.cpu) && unsupported(row.metal) && unsupported(row.cuda) {
    return Err(CanddingError::UnsupportedDtype {
      model: model.to_string(),
      dtype: dtype.as_str().to_string(),
    });
  }
  if unsupported(row.get(backend)) {
    let op = match backend {
      Backend::Cpu => format!(
        "{} matmul for this checkpoint (it is accelerator-only there)",
        dtype.as_str()
      ),
      Backend::Metal | Backend::Cuda => format!(
        "{} for this checkpoint (its registry cell reads unsupported there)",
        dtype.as_str()
      ),
    };
    return Err(CanddingError::UnsupportedOnDevice {
      model: model.to_string(),
      device: backend.name().to_string(),
      op,
    });
  }
  Ok(())
}

#[cfg(test)]
mod tests;
