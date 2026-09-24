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
/// `embed::sparse::build::reject_unsupported_sparse_dtype`, reading the descriptor's own per-device row:
/// `row.metal == Unsupported` only when the dtype is unsupported on every device, and a CPU-only `Unsupported`
/// cell for a dtype this checkpoint computes correctly on an accelerator and not on the CPU — every registered
/// reranker's F16, whose CPU scores miss the checkpoint's half-precision ceiling, and BF16, which candle cannot
/// multiply on the CPU.
pub(super) fn reject_unsupported_rerank_dtype(
  model: &str,
  dtype: DType,
  dtype_backends: DtypeBackendSupport,
  device: &Device,
) -> Result<()> {
  let row = dtype_backends.row(dtype);
  if row.metal == Support::Unsupported {
    return Err(CanddingError::UnsupportedDtype {
      model: model.to_string(),
      dtype: dtype.as_str().to_string(),
    });
  }
  if device.is_cpu() && row.cpu == Support::Unsupported {
    return Err(CanddingError::UnsupportedOnDevice {
      model: model.to_string(),
      device: "cpu".to_string(),
      op: format!(
        "{} matmul for this checkpoint (it is accelerator-only there)",
        dtype.as_str()
      ),
    });
  }
  Ok(())
}

#[cfg(test)]
mod tests;
