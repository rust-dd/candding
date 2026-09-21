use super::*;
use crate::multi_vector::ScoreReduction;

/// `BAAI/bge-m3` is the first entry this registry carries (Phase 4a Part 2); Part 1's own
/// `the_entry_array_is_still_empty` predicted this exact test would replace it once a real entry landed. Part 3
/// adds the other two, so this catalog now carries three rather than one.
#[test]
fn bge_m3_is_registered_with_its_own_measured_shape() {
  let all = all();
  assert_eq!(all.len(), 3, "{all:?}");
  let descriptor = lookup("BAAI/bge-m3").expect("BAAI/bge-m3 must be registered");
  assert_eq!(descriptor.id, "BAAI/bge-m3");
  assert_eq!(descriptor.head, crate::models::MultiVectorHead::M3Colbert);
  assert!(
    !descriptor.keeps_cls_row,
    "bge-m3's own head drops the classification row"
  );
  assert_eq!(descriptor.projection_in, 1024);
  assert_eq!(descriptor.projection_out, 1024);
  assert!(
    descriptor.projection_bias,
    "colbert_linear.pt carries a bias"
  );
  assert!(descriptor.normalize);
  assert_eq!(
    descriptor.score_reduction,
    ScoreReduction::MeanByQueryLength
  );
  assert_eq!(descriptor.query_marker, None);
  assert_eq!(descriptor.document_marker, None);
  assert_eq!(descriptor.query_length, None);
  assert_eq!(descriptor.phase, 4);
}

/// The trap this milestone's own brief names by name, stated as data rather than assumed from the doc comment
/// alone: both Stanford-ColBERT-style entries contradict `BAAI/bge-m3` in both of the ways the design document
/// warns about — they keep the classification row it drops, and they take the plain sum where it divides by the
/// query length. The falsifiable half of this claim lives elsewhere, by construction: `models::multi_vector::
/// stanford_colbert`'s own `the_classification_row_is_kept_not_dropped` fails under the mutation that would
/// silently reproduce `m3_colbert::M3Colbert`'s convention instead (recorded, reverted, in this part's own
/// report), and `golden_multi_vector`'s `late_interaction_scores_match_the_reference` reads `score_reduction`
/// from this same registry rather than a hardcoded formula, so a wrong value here fails a real score comparison
/// once the golden fixtures exist, not only this data-level assertion.
#[test]
fn the_two_stanford_colbert_entries_contradict_bge_m3s_two_conventions() {
  for id in [
    "colbert-ir/colbertv2.0",
    "answerdotai/answerai-colbert-small-v1",
  ] {
    let descriptor = lookup(id).unwrap_or_else(|| panic!("{id} must be registered"));
    assert_eq!(
      descriptor.head,
      crate::models::MultiVectorHead::StanfordColbert
    );
    assert!(
      descriptor.keeps_cls_row,
      "{id}: both Stanford-ColBERT-style checkpoints keep the classification row"
    );
    assert_eq!(
      descriptor.score_reduction,
      ScoreReduction::Sum,
      "{id}: both take the plain MaxSim sum, not bge-m3's mean-by-query-length"
    );
    assert!(
      !descriptor.projection_bias,
      "{id}: neither checkpoint's own root linear.weight publishes a bias"
    );
    assert_eq!(descriptor.query_marker.as_deref(), Some("[unused0] "));
    assert_eq!(descriptor.document_marker.as_deref(), Some("[unused1] "));
    assert_eq!(descriptor.query_length, Some(32));
    assert_eq!(descriptor.phase, 4);
  }
}

/// The two checkpoints differ only in their projection's own shape and their document-side truncation cap —
/// every other fact this registry carries for them is identical, confirmed field by field rather than assumed
/// from the shared `head` alone.
#[test]
fn colbertv2_and_answerai_small_differ_only_in_projection_shape_and_document_length() {
  let big = lookup("colbert-ir/colbertv2.0").unwrap();
  let small = lookup("answerdotai/answerai-colbert-small-v1").unwrap();
  assert_eq!(big.projection_in, 768);
  assert_eq!(big.projection_out, 128);
  assert_eq!(big.default_max_length, 180);
  assert_eq!(small.projection_in, 384);
  assert_eq!(small.projection_out, 96);
  assert_eq!(small.default_max_length, 300);
  assert_eq!(big.query_length, small.query_length);
  assert_eq!(big.keeps_cls_row, small.keeps_cls_row);
  assert_eq!(big.score_reduction, small.score_reduction);
  assert_eq!(big.query_marker, small.query_marker);
  assert_eq!(big.document_marker, small.document_marker);
}

/// The golden-run outcome, measured rather than assumed: F32 real and `Verified` on both backends; F16 and BF16
/// both `Unsupported` everywhere, a different resolution from the sparse sibling's own F16 (`accel_only_dtypes`)
/// because this head's own numbers miss the tolerance on *both* devices rather than clearing Metal — see
/// `BGE_M3_MULTI_VECTOR`'s own doc comment for the exact commands and figures.
#[test]
fn the_golden_run_outcome_is_recorded_accurately() {
  let descriptor = lookup("BAAI/bge-m3").unwrap();
  assert_eq!(descriptor.backends.cpu, crate::registry::Support::Verified);
  assert_eq!(
    descriptor.backends.metal,
    crate::registry::Support::Verified
  );
  assert_eq!(descriptor.backends.cuda, crate::registry::Support::Untested);
  assert_eq!(descriptor.dtypes.f32, crate::registry::Support::Verified);
  assert_eq!(
    descriptor.dtypes.f16,
    crate::registry::Support::Unsupported,
    "F16 misses the row-content tolerance on both the processor and the accelerator"
  );
  assert_eq!(
    descriptor.dtypes.bf16,
    crate::registry::Support::Unsupported,
    "BF16 misses the row-content tolerance on the accelerator; the processor refuses it unconditionally"
  );
}

/// The two Stanford-ColBERT-style entries both pass every dtype's golden suite on both devices — computed on
/// every cell but the one `resolve_dtype` refuses outright, a cleaner outcome than `BAAI/bge-m3`'s own head,
/// measured rather than assumed to match it: `colbertv2.rs`'s and `answerai_colbert_small.rs`'s own doc comments
/// name the exact commands and timings for each of the twelve modules (six per entry) this asserts the recorded
/// outcome of.
#[test]
fn both_stanford_colbert_entries_pass_every_dtype_on_both_devices() {
  for id in [
    "colbert-ir/colbertv2.0",
    "answerdotai/answerai-colbert-small-v1",
  ] {
    let descriptor = lookup(id).unwrap();
    assert_eq!(
      descriptor.backends.cpu,
      crate::registry::Support::Verified,
      "{id}"
    );
    assert_eq!(
      descriptor.backends.metal,
      crate::registry::Support::Verified,
      "{id}"
    );
    assert_eq!(
      descriptor.backends.cuda,
      crate::registry::Support::Untested,
      "{id}"
    );
    for (label, status) in [
      ("f32", descriptor.dtypes.f32),
      ("f16", descriptor.dtypes.f16),
      ("bf16", descriptor.dtypes.bf16),
    ] {
      assert_eq!(status, crate::registry::Support::Verified, "{id} {label}");
    }
  }
}

/// Case-insensitive lookup, mirroring `registry::sparse`'s own tests for the dense and sparse catalogs.
#[test]
fn lookup_is_case_insensitive() {
  assert!(lookup("baai/BGE-M3").is_some());
  assert!(lookup("nonexistent/model").is_none());
}

#[test]
fn by_phase_finds_it_under_four_and_nowhere_else() {
  assert_eq!(by_phase(4).len(), 3);
  assert!(by_phase(3).is_empty());
}

/// `BAAI/bge-m3`'s own multi-vector entry carries no `accel_only_dtypes`: F16 fails on both devices rather than
/// clearing one of them, so there is no accelerator-only dtype for this field to name (`Unsupported` already
/// covers "fails everywhere," the same distinction `registry::sparse::NAVER_SPLADE_CODE_06B`'s own F16 makes
/// against `registry::sparse::BGE_M3_SPARSE`'s).
#[test]
fn dtype_needs_accelerator_is_false_because_nothing_is_accelerator_only_here() {
  assert!(!dtype_needs_accelerator(
    "BAAI/bge-m3",
    candle_core::DType::F16
  ));
}

/// The reviewer's own reproduction (`.superpowers/sdd/phase-4a-review.md`, I2): `query_marker`/`document_marker`
/// used to be `Option<&'static str>`, which compiles but is not `DeserializeOwned` — serde's derive reacts to a
/// `'static`-bound field by emitting `impl Deserialize<'static>` rather than `impl<'de> Deserialize<'de>`, so
/// `serde_json::from_str::<MultiVectorDescriptor>` failed to compile with E0597 even though `serde_json::
/// to_string` worked fine. Both fields are `Option<String>` now; this proves the full round trip compiles and
/// recovers the original value, the same guarantee `ModelDescriptor`/`SparseDescriptor` already have.
#[test]
fn the_descriptor_round_trips_through_owned_json_deserialization() {
  let descriptor = lookup("colbert-ir/colbertv2.0").unwrap();
  let json = serde_json::to_string(&descriptor).unwrap();
  let restored: MultiVectorDescriptor = serde_json::from_str(&json).unwrap();
  assert_eq!(restored, descriptor);
}

/// No catalog entry may be left `Pending`: this milestone's own commit is the one whose golden runs prove the
/// flip, the multi-vector registry's own counterpart of
/// `registry::tests::sparse::invariants::every_registered_sparse_entry_has_already_flipped_past_pending`.
#[test]
fn every_registered_multi_vector_entry_has_already_flipped_past_pending() {
  for d in all() {
    assert_ne!(
      d.backends.cpu,
      crate::registry::Support::Pending,
      "{}",
      d.id
    );
    assert_ne!(
      d.backends.metal,
      crate::registry::Support::Pending,
      "{}",
      d.id
    );
    assert_ne!(
      d.backends.cuda,
      crate::registry::Support::Pending,
      "{}",
      d.id
    );
    for status in [d.dtypes.f32, d.dtypes.f16, d.dtypes.bf16] {
      assert_ne!(status, crate::registry::Support::Pending, "{}", d.id);
    }
  }
}
