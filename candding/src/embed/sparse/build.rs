//! Free helpers for `SparseTextEmbeddingBuilder::build`: the MiniCOIL side repository and two refusals.

use candle_core::DType;
use candle_core::Device;

use crate::error::CanddingError;
use crate::error::Result;
use crate::hub;
use crate::hub::ModelSource;
use crate::loader;
use crate::models;
use crate::registry::Backend;
use crate::registry::DtypeBackendSupport;
use crate::registry::Support;
use crate::registry::sparse::SparseComputation;
use crate::registry::sparse::SparseDescriptor;

/// Resolves `SparseHead::MiniCoil`'s side files from `head_source` at the pinned `head_revision` (`"main"` only
/// for a hand-built descriptor that leaves it unset); `None` for every other head.
pub(super) fn resolve_minicoil_side(
  descriptor: &SparseDescriptor,
) -> Result<Option<loader::MiniCoilSideFiles>> {
  if descriptor.head != models::SparseHead::MiniCoil {
    return Ok(None);
  }
  let head_source = descriptor
    .head_source
    .as_deref()
    .ok_or(CanddingError::MissingHeadSource)?;
  let revision = descriptor.head_revision.as_deref().unwrap_or("main");
  let source = ModelSource::parse(head_source, revision);
  let dir = hub::resolve(&source, crate::registry::WeightsFormat::Npy)?;
  Ok(Some(loader::discover_minicoil_files(&dir)?))
}

/// The sparse counterpart of `builder::reject_unsupported_dtype`, reading the descriptor's own per-device row.
pub(super) fn reject_unsupported_sparse_dtype(
  model: &str,
  dtype: DType,
  dtype_backends: DtypeBackendSupport,
  device: &Device,
) -> Result<()> {
  let row = dtype_backends.row(dtype);
  if row.metal == Support::Unsupported {
    return Err(CanddingError::UnsupportedDtype {
      model: model.to_string(),
      dtype,
    });
  }
  if device.is_cpu() && row.cpu == Support::Unsupported {
    return Err(CanddingError::UnsupportedOnDevice {
      model: model.to_string(),
      backend: Backend::Cpu,
      dtype,
    });
  }
  Ok(())
}

/// Refuses a `Computed` entry (`Qdrant/bm25`) before anything is fetched; `Bm25TextEmbedding::builder()` loads it.
pub(super) fn reject_computed_entry(descriptor: &SparseDescriptor) -> Result<()> {
  if descriptor.computation == SparseComputation::Computed {
    return Err(CanddingError::ComputedSparseModel {
      hint: "Bm25TextEmbedding::builder()".to_string(),
    });
  }
  Ok(())
}

#[cfg(test)]
mod tests;
