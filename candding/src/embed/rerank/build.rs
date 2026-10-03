//! What `TextCrossEncoderBuilder::build` decides from the descriptor alone, kept apart so each decision is tested
//! without a download: the head's conventions, the architecture key and the dtype refusal.

use std::path::Path;

use candle_core::DType;
use candle_core::Device;

use crate::error::CanddingError;
use crate::error::Result;
use crate::loader;
use crate::models::RerankConventions;
use crate::models::xlm_roberta_flash;
use crate::registry::Backend;
use crate::registry::BackendSupport;
use crate::registry::DtypeBackendSupport;
use crate::registry::Family;
use crate::registry::Support;
use crate::registry::rerank::RerankDescriptor;

/// Copies the descriptor's head, activation, ALiBi variant and position scheme into `RerankConventions`.
pub(super) fn conventions_from_descriptor(descriptor: &RerankDescriptor) -> RerankConventions {
  RerankConventions {
    head: descriptor.head,
    score_activation: descriptor.score_activation,
    alibi_variant: descriptor.alibi_variant,
    position_scheme: descriptor.position_scheme,
  }
}

/// The key `models::load_rerank` dispatches on: `config.json`'s architecture, or `xlm_roberta_flash::ARCHITECTURE`
/// for a flash entry, whose checkpoints publish no `model_type`.
pub(super) fn architecture(descriptor: &RerankDescriptor, config: &Path) -> Result<String> {
  if descriptor.family == Family::XlmRobertaFlash {
    return Ok(xlm_roberta_flash::ARCHITECTURE.to_string());
  }
  loader::read_architecture(config)
}

/// Like the sparse and multi-vector refusals, but cell by cell: a rerank entry's exceptions can refuse one
/// device's dtype while another's run is pending, so a refused Metal cell does not mean refused everywhere.
pub(super) fn reject_unsupported_rerank_dtype(
  model: &str,
  dtype: DType,
  dtype_backends: DtypeBackendSupport,
  device: &Device,
) -> Result<()> {
  refuse_on(model, dtype, dtype_backends.row(dtype), Backend::of(device))
}

/// One backend's decision: `UnsupportedDtype` when every cell refuses, `UnsupportedOnDevice` when this one does;
/// split from the device so the default suite checks every backend.
fn refuse_on(model: &str, dtype: DType, row: BackendSupport, backend: Backend) -> Result<()> {
  let unsupported = |support: Support| support == Support::Unsupported;
  if unsupported(row.cpu) && unsupported(row.metal) && unsupported(row.cuda) {
    return Err(CanddingError::UnsupportedDtype {
      model: model.to_string(),
      dtype,
    });
  }
  if unsupported(row.get(backend)) {
    return Err(CanddingError::UnsupportedOnDevice {
      model: model.to_string(),
      backend,
      dtype,
    });
  }
  Ok(())
}

#[cfg(test)]
mod tests;
