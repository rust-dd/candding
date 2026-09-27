//! `MultiVectorTextEmbeddingBuilder::build`'s dtype refusal and the two Part 3 additions its query-side
//! tokenizer needs, split out of `multi_vector.rs` (now `multi_vector/builder.rs`) to keep that file comfortably
//! under the house 300-line cap the way `embed::sparse`'s own `build.rs` already does for its sibling.

use std::path::Path;

use candle_core::DType;
use candle_core::Device;

use crate::error::CanddingError;
use crate::error::Result;
use crate::models::MultiVectorConventions;
use crate::models::MultiVectorHead;
use crate::registry::DtypeBackendSupport;
use crate::registry::Support;
use crate::registry::multi_vector::MultiVectorDescriptor;
use crate::tokenizer::PadToken;
use crate::tokenizer::TextTokenizer;

/// Maps a `MultiVectorDescriptor`'s own per-checkpoint fields onto the `MultiVectorConventions`
/// `models::load_multi_vector` reads, split out of `MultiVectorTextEmbeddingBuilder::build` so this mapping has a
/// test of its own: `build` only ever reaches this struct literal after a real `hub::resolve` download, so before
/// this split nothing in `cargo test --workspace` exercised it at all — hardcoding a field here, or swapping two,
/// left every unit test green (`.superpowers/sdd/phase-4b-review.md`, I3, one level above the load-path gap that
/// finding names directly for `attends_to_mask_tokens`, and the same gap `keeps_cls_row`/`normalize`/
/// `projection_bias` share at this same level — see `tests::conventions_from_descriptor_carries_every_field_
/// without_swapping_or_hardcoding_one`, which fails under either mutation).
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

/// Registers `marker` (its own trailing space trimmed off first) as a special token on `tokenizer`, or does
/// nothing for `None` (`BAAI/bge-m3`, which names neither a query nor a document marker). The trailing space
/// lives in `MultiVectorDescriptor::query_marker`/`document_marker` because that is the literal string the
/// reference concatenates ahead of a text (`.superpowers/sdd/phase-4-facts.md` §1.2), not because the *token*
/// registered with the tokenizer includes it — `TextTokenizer::register_special_tokens`'s own doc explains why
/// the bare marker is what has to become atomic, and the reference's own `_register_prefix_tokens` registers the
/// same bare form.
pub(super) fn register_marker(tokenizer: &mut TextTokenizer, marker: Option<&str>) -> Result<()> {
  if let Some(marker) = marker {
    tokenizer.register_special_tokens(&[marker.trim()])?;
  }
  Ok(())
}

/// The query-side tokenizer a `MultiVectorTextEmbeddingBuilder` builds beside its ordinary document one —
/// identical to it (same file, same `max_length`, same ordinary padding token) when the descriptor names no
/// fixed query length (`BAAI/bge-m3`), or a dedicated fixed-length, mask-padded one otherwise
/// (`colbert-ir/colbertv2.0`, `answerdotai/answerai-colbert-small-v1`, `jinaai/jina-colbert-v2`:
/// `.superpowers/sdd/phase-4-facts.md` §1.2/§2.2/§3.2 — `query_maxlen: 32`, filled past the real content with
/// the checkpoint's own mask id, not `[PAD]`). `query_length` is capped at `max_position_embeddings` the same
/// defensive way `build`'s own `max_length` already is, even though no catalog entry's `query_length` is
/// anywhere near a position table's own limit today. Registers the descriptor's own `query_marker` on whichever
/// tokenizer it builds, mirroring `register_marker`'s call for the document side in `build` itself.
///
/// `tokenizer_config` resolves the fill token's own name through `crate::tokenizer::read_mask_token` rather than
/// the literal `"[MASK]"` this function hardcoded before `jinaai/jina-colbert-v2` landed: that checkpoint's own
/// SentencePiece vocabulary names its mask token `<mask>`, not `[MASK]`, measured directly by the query-side
/// golden mismatch a hardcoded literal produced (cosine ~0.90 against the reference, both sides' padding
/// positions filled with the wrong id — candding's own `<s>`/id-0 fallback for an unresolved name, not the
/// reference's real mask embedding). Both already-shipped `StanfordColbert` checkpoints' own
/// `tokenizer_config.json` files name a `mask_token` too, `"[MASK]"` — the same literal this function used to
/// hardcode — so they take `read_mask_token`'s named branch, not its fallback one, and are unaffected because the
/// name they carry already matches, not because of the fallback (`.superpowers/sdd/phase-4b-review.md`, I2). Only
/// a checkpoint whose own file names no `mask_token` at all reaches the fallback for real; no checkpoint in this
/// catalog does today. `BAAI/bge-m3` is the one shipped checkpoint that does name a different token (`<mask>`,
/// `AddedToken` form) and would have been affected by the identical bug — it is spared only because its own
/// descriptor carries no `query_length`, so it takes this function's `None` branch below and never calls
/// `read_mask_token` at all, not because of anything about the name it carries.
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
