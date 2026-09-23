//! Three helpers `SparseTextEmbeddingBuilder::build` calls, split out of `sparse.rs` once that file crossed the
//! house 300-line cap: resolving the second repository `SparseHead::MiniCoil` needs, refusing a dtype this
//! checkpoint cannot compute on the device `build` resolved, and refusing a `Computed` entry before any of the
//! other two ever run. None reads anything from a builder directly (see each function's own doc for why), so all
//! three stay free functions here rather than becoming methods that would need to borrow a `self` `build` has
//! already moved fields out of.

use candle_core::DType;
use candle_core::Device;

use crate::error::CanddingError;
use crate::error::Result;
use crate::hub;
use crate::hub::ModelSource;
use crate::loader;
use crate::models;
use crate::registry::DtypeBackendSupport;
use crate::registry::Support;
use crate::registry::sparse::SparseComputation;
use crate::registry::sparse::SparseDescriptor;

/// `SparseHead::MiniCoil`'s own per-word matrix, vocabulary and stopword list live in a second repository
/// (`descriptor.head_source`), never the one the builder's own `spec`/`descriptor.id` names — that one is always
/// the encoder's own, `jinaai/jina-embeddings-v2-small-en`. `None` for every other head, which names no
/// `head_source` at all. A free function rather than a `SparseTextEmbeddingBuilder` method: it reads nothing
/// from `self`, and `build`'s own `self.device` is already moved out of `self` by the time this would run, so a
/// method taking `&self` here would borrow a value one of its own fields had already moved past. `Npy` is
/// hardcoded rather than read from the descriptor: nothing about a `head_source` today is any other format,
/// since a head whose extra file needs a different one keeps it beside its own encoder instead, the way
/// `BAAI/bge-m3`'s `sparse_linear.pt` already does.
///
/// The second repository resolves at `descriptor.head_revision`, falling back to `"main"` only when a caller's
/// own hand-built descriptor leaves it unset — the registered entry always sets it, to the same commit
/// `scripts/gen_reference.py`'s `MINICOIL_SOURCE_REVISION` pins the golden fixture against. Before this pin
/// existed, `ModelSource::parse` always resolved `head_source` at `"main"`: `head::MiniCoilSparse::new`'s shape
/// guard refuses a matrix grown large enough to collide the dense and hashed index ranges, but a same-shape
/// retrain or a reordered vocabulary passes that guard and every other check while quietly disagreeing with
/// whatever commit the committed reference was generated against — a reproducibility gap the guard was never
/// positioned to close, since it reasons about shape, not content. Pinning the commit closes it the same way
/// `code_revision` already closes the analogous gap for a remote-code encoder: a caller resolving the registered
/// id resolves the same files every time, not whatever `main` happens to hold today.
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

/// The sparse counterpart of `builder::reject_unsupported_dtype`, reading the descriptor's own per-device row the
/// same way: `row.metal == Unsupported` only when the dtype is unsupported on every device, and a CPU-only
/// `Unsupported` cell for a dtype this checkpoint computes correctly on an accelerator and not on the CPU.
/// `BAAI/bge-m3`'s and the MiniCOIL entry's CPU F16 miss the half-precision tolerance where their Metal F16 clears
/// it (`registry::sparse`'s entry docs); loading either anyway on the CPU would hand back rows outside the
/// tolerance the catalog verified instead of a named error. A descriptor supplied through `descriptor(..)`
/// carries its own row, so nothing here looks the spec up in the registry a second time.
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

/// `Qdrant/bm25` (or any future entry sharing its shape) is refused here, before `build` ever calls `hub::
/// resolve`/`loader::discover`/`fs::read_to_string`, rather than left to fail confusingly on a snapshot
/// directory this pipeline would fetch nothing useful into (`WeightsFormat::NoWeights`'s own include patterns
/// are empty) or on a config file that was never fetched at all. `Bm25TextEmbedding::builder()` is this
/// descriptor's real entry point.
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
