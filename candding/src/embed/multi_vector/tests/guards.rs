//! Tests of `build::`'s pure, network-free functions — the dtype refusal, the `StanfordColbert`/`query_length`
//! pairing check, and the descriptor-to-`MultiVectorConventions` mapping — split out of `tests/mod.rs` once this
//! milestone's own addition (`conventions_from_descriptor`, `.superpowers/sdd/phase-4b-review.md` I3) pushed that
//! file over the house 300-line cap. Nothing here changed behaviour, only moved.

use super::*;

#[test]
fn a_multi_vector_dtype_the_catalog_marks_unsupported_is_rejected() {
  let dtypes = DtypeSupport {
    f32: Support::Verified,
    f16: Support::Unsupported,
    bf16: Support::Verified,
  };
  let err = build::reject_unsupported_multi_vector_dtype("m", DType::F16, dtypes, &Device::Cpu)
    .unwrap_err();
  assert!(
    matches!(err, CanddingError::UnsupportedDtype { .. }),
    "{err}"
  );
  assert!(err.to_string().contains("f16"), "{err}");
  assert!(
    build::reject_unsupported_multi_vector_dtype("m", DType::BF16, dtypes, &Device::Cpu).is_ok()
  );
}

/// The negative control for the accelerator-only combination neither `DtypeSupport` nor `Support` can express by
/// itself: `BAAI/bge-m3`'s own `accel_only_dtypes` is empty (no multi-vector entry marks one today), so this
/// proves a real registered id with nothing accelerator-only is never refused on the CPU. Unlike `embed::sparse::
/// tests::an_accelerator_only_sparse_dtype_is_refused_on_the_cpu_and_nowhere_else`, which has a real
/// accelerator-only entry (`BAAI/bge-m3`'s own sparse F16) to test the refusal itself against, this one cannot:
/// `CanddingError::UnsupportedOnDevice` (`reject_unsupported_multi_vector_dtype`'s second branch) and the CPU arm
/// of `support::multi_vector_dtype_runs_on` have no live coverage today, because no multi-vector entry reaches
/// either one (`.superpowers/sdd/phase-4a-review.md`, M4).
#[test]
fn a_multi_vector_dtype_with_no_accelerator_only_entry_is_never_refused_on_the_cpu() {
  let dtypes = DtypeSupport::verified();
  assert!(
    build::reject_unsupported_multi_vector_dtype("BAAI/bge-m3", DType::F16, dtypes, &Device::Cpu)
      .is_ok(),
    "bge-m3's own multi-vector entry marks no dtype accelerator-only yet"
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
