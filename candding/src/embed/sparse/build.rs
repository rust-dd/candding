//! Two helpers `SparseTextEmbeddingBuilder::build` calls, split out of `sparse.rs` once that file crossed the
//! house 300-line cap: resolving the second repository `SparseHead::MiniCoil` needs, and refusing a dtype this
//! checkpoint cannot compute on the device `build` resolved. Neither reads anything from a builder directly (see
//! each function's own doc for why), so both stay free functions here rather than becoming methods that would
//! need to borrow a `self` `build` has already moved fields out of.

use candle_core::DType;
use candle_core::Device;

use crate::error::CanddingError;
use crate::error::Result;
use crate::hub;
use crate::hub::ModelSource;
use crate::loader;
use crate::models;
use crate::registry;
use crate::registry::DtypeSupport;
use crate::registry::Support;
use crate::registry::sparse::SparseDescriptor;

/// `SparseHead::MiniCoil`'s own per-word matrix, vocabulary and stopword list live in a second repository
/// (`descriptor.head_source`), never the one the builder's own `spec`/`descriptor.id` names — that one is always
/// the encoder's own, `jinaai/jina-embeddings-v2-small-en`. `None` for every other head, which names no
/// `head_source` at all. A free function rather than a `SparseTextEmbeddingBuilder` method: it reads nothing
/// from `self`, and `build`'s own `self.device` is already moved out of `self` by the time this would run, so a
/// method taking `&self` here would borrow a value one of its own fields had already moved past. `Npy` is
/// hardcoded rather than read from the descriptor: nothing about a `head_source` today is any other format,
/// since a head whose extra file needs a different one keeps it beside its own encoder instead, the way
/// `BAAI/bge-m3`'s `sparse_linear.pt` already does. The second repository's own revision is always `"main"`,
/// unlike the reference generator, which pins a commit: adding a `head_revision` to `SparseEntry` is a schema
/// change (`SparseDescriptor`'s own JSON shape, `describe --json`'s contract, the generated `models.json`) for a
/// field only one entry would ever set, so it stays deferred until a second `head_source` needs it too, the same
/// call the design spec's own known-and-deferred list already makes. The gap the pin would close is narrower
/// than it looks, but it is not empty, and the two halves are worth separating. A vocabulary grown large enough
/// to collide the dense and hashed index ranges is caught by name at load regardless of which commit produced
/// it, because `head::MiniCoilSparse::new`'s shape guard reads the matrix's own row count rather than trusting
/// the repository. What no guard here can see is content drift at the same shape: the matrix retrained in place,
/// or the vocabulary reordered, both of which would pass every check and quietly disagree with whatever the
/// committed reference fixture was generated against. That is a reproducibility gap rather than a correctness
/// one, and it is why the pin is deferred rather than dismissed.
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
  let source = ModelSource::parse(head_source, "main");
  let dir = hub::resolve(&source, crate::registry::WeightsFormat::Npy)?;
  Ok(Some(loader::discover_minicoil_files(&dir)?))
}

/// The sparse counterpart of `builder::reject_unsupported_dtype`: a catalog entry marks a dtype `Unsupported`
/// when its own numbers do not survive it on any device, and `accel_only_dtypes` marks the one combination
/// neither `DtypeSupport` nor `Support` can say on its own — a dtype this checkpoint computes correctly on an
/// accelerator and not on the CPU. `BAAI/bge-m3`'s own F16 run panics on the `long` fixture on the CPU while
/// clearing every fixture on Metal (`registry::sparse`'s own doc), exactly this hazard; loading it anyway on the
/// CPU would hand back that panic instead of a named error.
pub(super) fn reject_unsupported_sparse_dtype(
  model: &str,
  dtype: DType,
  dtypes: DtypeSupport,
  device: &Device,
) -> Result<()> {
  if dtypes.status(dtype) == Support::Unsupported {
    return Err(CanddingError::UnsupportedDtype {
      model: model.to_string(),
      dtype: dtype.as_str().to_string(),
    });
  }
  if device.is_cpu() && registry::sparse::dtype_needs_accelerator(model, dtype) {
    return Err(CanddingError::UnsupportedOnDevice {
      model: model.to_string(),
      device: "cpu".to_string(),
      op: format!(
        "{} matmul for this checkpoint (it panics there)",
        dtype.as_str()
      ),
    });
  }
  Ok(())
}
