//! Tests of `build::`'s pure, network-free functions — the dtype refusal, the `StanfordColbert`/`query_length`
//! pairing check, and the descriptor-to-`MultiVectorConventions` mapping — split out of `tests/mod.rs` once
//! `conventions_from_descriptor` (`.superpowers/sdd/phase-4b-review.md` I3) pushed that file over the house
//! 300-line cap.

use super::*;
use crate::models::xlm_roberta_flash::PositionScheme;
use crate::registry::Backend;

fn row(cpu: Support, metal: Support, cuda: Support) -> BackendSupport {
  BackendSupport { cpu, metal, cuda }
}

/// One hand-built axis carrying all three shapes a row can take: f32 verified, f16 refused on the processor
/// alone, bf16 refused on every device. No registered multi-vector entry has the middle shape; a descriptor
/// supplied through `descriptor(..)` can, and this is what the builder does with it.
fn axis() -> DtypeBackendSupport {
  DtypeBackendSupport {
    f32: row(Support::Verified, Support::Verified, Support::Untested),
    f16: row(Support::Unsupported, Support::Verified, Support::Untested),
    bf16: row(
      Support::Unsupported,
      Support::Unsupported,
      Support::Unsupported,
    ),
  }
}

#[test]
fn a_cpu_only_unsupported_cell_is_refused_on_the_cpu_as_accelerator_only() {
  let err = build::reject_unsupported_multi_vector_dtype("m", DType::F16, axis(), &Device::Cpu)
    .unwrap_err();
  assert!(
    matches!(&err, CanddingError::UnsupportedOnDevice { model, backend: Backend::Cpu, dtype: DType::F16 } if model == "m"),
    "{err}"
  );
  let message = err.to_string();
  assert!(message.contains("accelerator-only"), "{message}");
  assert!(!message.contains("NaN"), "{message}");
}

#[test]
fn a_dtype_unsupported_on_every_device_is_refused_as_unsupported() {
  let err = build::reject_unsupported_multi_vector_dtype("m", DType::BF16, axis(), &Device::Cpu)
    .unwrap_err();
  assert!(
    matches!(&err, CanddingError::UnsupportedDtype { model, dtype: DType::BF16 } if model == "m"),
    "{err}"
  );
  assert!(err.to_string().contains("bf16"), "{err}");
}

#[test]
fn a_verified_cell_passes() {
  assert!(
    build::reject_unsupported_multi_vector_dtype("m", DType::F32, axis(), &Device::Cpu).is_ok()
  );
}

/// `BAAI/bge-m3`'s own multi-vector F16 misses tolerance on both devices, so its registered row refuses it
/// everywhere rather than on the processor alone.
#[test]
fn bge_m3_multi_vector_f16_is_refused_everywhere_through_its_registered_row() {
  let descriptor = crate::registry::multi_vector::lookup("BAAI/bge-m3").expect("registered");
  let err = build::reject_unsupported_multi_vector_dtype(
    "BAAI/bge-m3",
    DType::F16,
    descriptor.dtype_backends,
    &Device::Cpu,
  )
  .unwrap_err();
  assert!(
    matches!(
      err,
      CanddingError::UnsupportedDtype {
        dtype: DType::F16,
        ..
      }
    ),
    "{err}"
  );
}

/// `.superpowers/sdd/phase-4b-review.md`, I3, at the builder level: `MultiVectorTextEmbeddingBuilder::build` only
/// ever reaches `build::conventions_from_descriptor`'s own struct literal after a real `hub::resolve` download, so
/// nothing in `cargo test --workspace` exercised it before this function was split out on purpose to be testable.
/// Every field below is set to a value distinct from every other field's own value (and, for the two `usize`
/// fields, from each other) so a build that hardcoded one field or swapped two fails this exact assertion rather
/// than coincidentally agreeing with a plausible-looking default.
#[test]
fn conventions_from_descriptor_carries_every_field_without_swapping_or_hardcoding_one() {
  let mut descriptor = stub_descriptor();
  descriptor.keeps_cls_row = true;
  descriptor.projection_in = 7;
  descriptor.projection_out = 5;
  descriptor.projection_bias = true;
  descriptor.normalize = true;
  descriptor.attends_to_mask_tokens = true;
  descriptor.position_scheme = Some(PositionScheme::Absolute);
  let conventions = build::conventions_from_descriptor(&descriptor);
  assert!(
    conventions.keeps_cls_row,
    "keeps_cls_row must carry through"
  );
  assert_eq!(
    conventions.projection_in, 7,
    "projection_in must not be swapped with projection_out"
  );
  assert_eq!(
    conventions.projection_out, 5,
    "projection_out must not be swapped with projection_in"
  );
  assert!(
    conventions.projection_bias,
    "projection_bias must carry through"
  );
  assert!(conventions.normalize, "normalize must carry through");
  assert!(
    conventions.attends_to_mask_tokens,
    "attends_to_mask_tokens must carry through"
  );
  assert_eq!(
    conventions.position_scheme,
    Some(PositionScheme::Absolute),
    "position_scheme must carry through"
  );
}

/// `jinaai/jina-colbert-v2`'s registered descriptor maps onto the rotary scheme its encoder's load compares with
/// the checkpoint's `config.json`.
#[test]
fn the_registered_flash_entry_maps_onto_its_rotary_scheme() {
  let descriptor =
    crate::registry::multi_vector::lookup("jinaai/jina-colbert-v2").expect("registered");
  assert_eq!(
    build::conventions_from_descriptor(&descriptor).position_scheme,
    Some(PositionScheme::Rotary)
  );
}

/// `.superpowers/sdd/phase-4a-review.md`, I3: `StanfordColbert::select_query_rows` keeps every position
/// unconditionally, correct only when the query tokenizer padded to the checkpoint's own fixed width with
/// `[MASK]` — which only happens when the descriptor names a `query_length`. A caller-supplied descriptor can
/// name `MultiVectorHead::StanfordColbert` without one, so `build` refuses that pairing rather than silently
/// building an ordinary batch-longest tokenizer whose pad rows would count toward `MaxSim` as real content.
#[test]
fn a_stanford_colbert_descriptor_with_no_query_length_is_refused() {
  let mut descriptor = stub_descriptor();
  descriptor.head = MultiVectorHead::StanfordColbert;
  let err = build::require_fixed_query_length("m", &descriptor).unwrap_err();
  assert!(
    matches!(err, CanddingError::MissingQueryLength { .. }),
    "{err}"
  );
}

#[test]
fn a_stanford_colbert_descriptor_with_a_query_length_is_accepted() {
  let mut descriptor = stub_descriptor();
  descriptor.head = MultiVectorHead::StanfordColbert;
  descriptor.query_length = Some(32);
  assert!(build::require_fixed_query_length("m", &descriptor).is_ok());
}

/// `BAAI/bge-m3`'s own head marks no `query_length` and needs none: `M3Colbert::forward_query` is `forward`, so
/// this pairing is not the one I3 names and must stay accepted.
#[test]
fn an_m3_colbert_descriptor_with_no_query_length_is_unaffected() {
  let descriptor = stub_descriptor();
  assert!(build::require_fixed_query_length("m", &descriptor).is_ok());
}
