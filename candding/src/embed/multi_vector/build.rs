//! What `MultiVectorTextEmbeddingBuilder::build` decides from the descriptor: the conventions, the dtype refusal
//! and the query-side tokenizer.

use std::path::Path;

use candle_core::DType;
use candle_core::Device;

use crate::error::CanddingError;
use crate::error::Result;
use crate::models::MultiVectorConventions;
use crate::models::MultiVectorHead;
use crate::registry::Backend;
use crate::registry::DtypeBackendSupport;
use crate::registry::Support;
use crate::registry::multi_vector::MultiVectorDescriptor;
use crate::tokenizer::PadToken;
use crate::tokenizer::TextTokenizer;

/// Kept out of `build`, which reaches it only after a download, so a test can catch a hardcoded or swapped field.
pub(super) fn conventions_from_descriptor(
  descriptor: &MultiVectorDescriptor,
) -> MultiVectorConventions {
  MultiVectorConventions {
    keeps_cls_row: descriptor.keeps_cls_row,
    projection_in: descriptor.projection_in,
    projection_out: descriptor.projection_out,
    projection_bias: descriptor.projection_bias,
    normalize: descriptor.normalize,
    attends_to_mask_tokens: descriptor.attends_to_mask_tokens,
    position_scheme: descriptor.position_scheme,
  }
}

/// The multi-vector counterpart of `embed::sparse::build::reject_unsupported_sparse_dtype`, reading the
/// descriptor's own per-device row: `row.metal == Unsupported` only when the dtype is unsupported on every device,
/// and a CPU-only `Unsupported` cell for a dtype this checkpoint computes correctly on an accelerator and not on
/// the CPU. No multi-vector entry has such a cell today; a descriptor supplied through `descriptor(..)` can.
pub(super) fn reject_unsupported_multi_vector_dtype(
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

/// `StanfordColbert::select_query_rows` keeps every position of a query unconditionally, correct only when the
/// query was tokenized to the checkpoint's own fixed width and padded with `[MASK]` past its real content —
/// `build_query_tokenizer` (below) only builds that tokenizer when `descriptor.query_length` is `Some`, and
/// falls through to an ordinary batch-longest `[PAD]` tokenizer otherwise. `MultiVectorTextEmbeddingBuilder::
/// descriptor` is public precisely so a caller can supply a head outside the registry, so a `StanfordColbert`
/// descriptor with `query_length: None` is reachable from outside the crate today: every `[PAD]` row a batch
/// picks up would then count toward `MaxSim` as if it were real content, with no error and a plausible-looking
/// score. Refused here, at `build` time, rather than left to produce one.
pub(super) fn require_fixed_query_length(
  model: &str,
  descriptor: &MultiVectorDescriptor,
) -> Result<()> {
  if descriptor.head == MultiVectorHead::StanfordColbert && descriptor.query_length.is_none() {
    return Err(CanddingError::MissingQueryLength {
      model: model.to_string(),
    });
  }
  Ok(())
}

/// Registers the bare marker as a special token; its trailing space belongs to the prompt string, not the token.
pub(super) fn register_marker(tokenizer: &mut TextTokenizer, marker: Option<&str>) -> Result<()> {
  if let Some(marker) = marker {
    tokenizer.register_special_tokens(&[marker.trim()])?;
  }
  Ok(())
}

/// The query-side tokenizer: the document one's twin without a `query_length`, else fixed-length and filled with
/// the mask token `tokenizer_config.json` names (`<mask>` for `jinaai/jina-colbert-v2`, `[MASK]` for the others).
pub(super) fn build_query_tokenizer(
  tokenizer_path: &Path,
  max_length: usize,
  pad: PadToken,
  descriptor: &MultiVectorDescriptor,
  max_position_embeddings: usize,
  tokenizer_config: Option<&Path>,
) -> Result<TextTokenizer> {
  let mut tokenizer = match descriptor.query_length {
    Some(query_length) => {
      let mask_token = crate::tokenizer::read_mask_token(tokenizer_config)?;
      TextTokenizer::from_file_fixed_length(
        tokenizer_path,
        query_length.min(max_position_embeddings),
        PadToken::Named(mask_token),
      )?
    }
    None => TextTokenizer::from_file(tokenizer_path, max_length, pad)?,
  };
  register_marker(&mut tokenizer, descriptor.query_marker.as_deref())?;
  Ok(tokenizer)
}
