use candle_core::DType;

use crate::models::SparseHead;
use crate::registry::Family;
use crate::registry::Support;
use crate::registry::WeightsFormat;
use crate::registry::sparse;
use crate::registry::sparse::SparseComputation;
use crate::registry::sparse::SparseDescriptor;

/// Three of the six entries' shape, quoted verbatim from the design document rather than re-derived, so a typo
/// in any field is caught here rather than only by a numeric mismatch deep inside a golden test's failure
/// message. `default_max_length` is SPLADE's own model limit (`config.json`'s `max_position_embeddings`),
/// deliberately not its published tokenizer's baked-in 128-token truncation —
/// `golden_sparse.rs`'s `long_and_empty_inputs_count_like_the_reference` is what would catch that distinction
/// going stale. The other three (`minicoil`, `bm42`, `bm25`) each carry their own dedicated test below, since
/// each shares an id with (or, for `minicoil`, names a second repository beside) another catalog entry, or —
/// `bm25`'s own case — has no `family`, `weights` or device/dtype status this test's own simple field-by-field
/// style would print honestly.
#[test]
fn three_of_the_six_sparse_entries_carry_the_spec_values() {
  let splade = sparse::lookup("prithivida/Splade_PP_en_v1").expect("registered");
  assert_eq!(splade.family, Some(Family::Bert));
  assert_eq!(splade.head, SparseHead::SpladeMlm);
  assert_eq!(splade.vocab_size, 30522);
  assert_eq!(splade.default_max_length, 512);
  assert_eq!(splade.license, "Apache-2.0");
  assert_eq!(splade.size_gb, 0.44);
  assert_eq!(splade.phase, 3);
  assert_eq!(splade.weights, WeightsFormat::Pickle);
  assert!(!splade.gated);

  let bge_m3 = sparse::lookup("baai/bge-m3").expect("lookup is case-insensitive");
  assert_eq!(bge_m3.id, "BAAI/bge-m3");
  assert_eq!(bge_m3.family, Some(Family::XlmRoberta));
  assert_eq!(bge_m3.head, SparseHead::M3Linear);
  assert_eq!(bge_m3.vocab_size, 250002);
  assert_eq!(bge_m3.default_max_length, 8192);
  assert_eq!(bge_m3.license, "MIT");
  assert_eq!(bge_m3.size_gb, 2.27);
  assert_eq!(bge_m3.phase, 3);
  assert_eq!(bge_m3.weights, WeightsFormat::Pickle);
  assert!(!bge_m3.gated);

  let splade_code = sparse::lookup("naver/splade-code-06B").expect("registered");
  assert_eq!(splade_code.family, Some(Family::Qwen3));
  assert_eq!(splade_code.head, SparseHead::SpladeTied);
  assert_eq!(splade_code.vocab_size, 151936);
  assert_eq!(splade_code.default_max_length, 1024);
  assert_eq!(splade_code.license, "NAVER Non-Commercial (Splade-Code)");
  assert_eq!(splade_code.size_gb, 1.19);
  assert_eq!(splade_code.phase, 3);
  assert_eq!(splade_code.weights, WeightsFormat::Safetensors);
  assert!(!splade_code.gated);

  assert_eq!(sparse::all().len(), 6);
}

/// `Qdrant/minicoil-v1`'s own entry keeps `jinaai/jina-embeddings-v2-small-en`'s repository id — the encoder it
/// reuses, already a dense entry of its own — and names its own second repository through `head_source`, pinned
/// to a commit through `head_revision`, the two fields none of the other three entries set. `vocab_size` is
/// 19125, the matrix's own first dimension and one more than the vocabulary file's own 19124 words, since
/// identifier zero is reserved for an unrecognized word.
#[test]
fn minicoil_keeps_the_encoders_repository_id_and_names_its_own_pinned_head_source() {
  let minicoil = sparse::lookup("jinaai/jina-embeddings-v2-small-en").expect("registered");
  assert_eq!(minicoil.family, Some(Family::JinaBert));
  assert_eq!(minicoil.head, SparseHead::MiniCoil);
  assert_eq!(minicoil.vocab_size, 19125);
  assert_eq!(minicoil.default_max_length, 8192);
  assert_eq!(minicoil.license, "Apache-2.0");
  assert_eq!(minicoil.phase, 3);
  assert_eq!(minicoil.weights, WeightsFormat::Safetensors);
  assert!(!minicoil.gated);
  assert_eq!(minicoil.head_source.as_deref(), Some("Qdrant/minicoil-v1"));
  assert_eq!(
    minicoil.head_revision.as_deref(),
    Some("4a7b05822a7a246d25778508593fff58fe574dfe")
  );

  for descriptor in sparse::all() {
    if descriptor.id != minicoil.id {
      assert_eq!(descriptor.head_source, None, "{}", descriptor.id);
      assert_eq!(descriptor.head_revision, None, "{}", descriptor.id);
    }
  }
}

/// `BAAI/bge-m3` is a second row for the same repository id, registered in the sparse list beside the dense one
/// rather than replacing or merging into it — the shape the repository actually has, one set of weights behind
/// two independently statused entries. The dense entry's own statuses are this test's negative control: a bug
/// that let registering the sparse row disturb the dense one would still pass every dense registry test that
/// only inspects the dense list, so this checks the dense lookup directly rather than trusting that silence.
#[test]
fn bge_m3_sparse_is_a_second_row_beside_the_untouched_dense_entry() {
  let dense = crate::registry::lookup("BAAI/bge-m3").expect("the dense entry still exists");
  assert_eq!(dense.dim, 1024);
  assert!(sparse::lookup("BAAI/bge-m3").is_some());
}

/// `bm42` is the second sparse entry to share an id with an already-registered dense one, the same shape
/// `bge_m3_sparse_is_a_second_row_beside_the_untouched_dense_entry` proves for `BAAI/bge-m3` — except this one's
/// own head needs nothing beyond that one repository at all, confirmed here by asserting `head_source` and
/// `head_revision` are both `None` rather than merely not checking them.
#[test]
fn bm42_is_a_second_row_beside_the_untouched_dense_bert_entry_and_names_no_second_repository() {
  let dense = crate::registry::lookup("sentence-transformers/all-MiniLM-L6-v2")
    .expect("the dense entry still exists");
  assert_eq!(dense.dim, 384);

  let bm42 = sparse::lookup("sentence-transformers/all-MiniLM-L6-v2").expect("registered");
  assert_eq!(bm42.family, Some(Family::Bert));
  assert_eq!(bm42.head, SparseHead::Bm42);
  assert_eq!(bm42.vocab_size, 30522);
  assert_eq!(bm42.default_max_length, 256);
  assert_eq!(bm42.license, "Apache-2.0");
  assert_eq!(bm42.size_gb, 0.09);
  assert_eq!(bm42.phase, 3);
  assert_eq!(bm42.weights, WeightsFormat::Safetensors);
  assert!(!bm42.gated);
  assert_eq!(bm42.head_source, None);
  assert_eq!(bm42.head_revision, None);
}

/// `bm25` is the one entry with no encoder, no weights and no device or dtype axis at all — `Support::
/// NotApplicable` everywhere `bm42`, three lines above, is `Verified`/`Untested`, and `None` where `bm42` names
/// `Some(Family::Bert)`. This is the test the spec's own "decide how the entry expresses that" instruction is
/// about: a mistake that quietly turned any of these back into a value that reads as verified (`Support::
/// Untested`, say, or a guessed `Family`) would pass `three_of_the_six_sparse_entries_carry_the_spec_values`'s own
/// style of test not at all, since that one does not touch this id — this is the one place that would catch it.
#[test]
fn bm25_is_a_computed_entry_with_no_encoder_weights_or_device_or_dtype_status() {
  let bm25 = sparse::lookup("Qdrant/bm25").expect("registered");
  assert_eq!(bm25.family, None);
  assert_eq!(bm25.head, SparseHead::Bm25);
  assert_eq!(bm25.vocab_size, 0);
  assert_eq!(bm25.license, "Apache-2.0");
  assert_eq!(bm25.phase, 3);
  assert_eq!(bm25.weights, WeightsFormat::NoWeights);
  assert!(!bm25.gated);
  assert_eq!(bm25.head_source, None);
  assert_eq!(bm25.head_revision, None);
  assert_eq!(bm25.computation, SparseComputation::Computed);
  for status in [
    bm25.backends.cpu,
    bm25.backends.metal,
    bm25.backends.cuda,
    bm25.dtypes.f32,
    bm25.dtypes.f16,
    bm25.dtypes.bf16,
  ] {
    assert_eq!(status, Support::NotApplicable);
  }
}

/// Unconditional: the sparse registry's only guard against a forgotten flip now that `PENDING_ALLOWED` is gone,
/// proving the golden runs each entry's own commit made really did flip it past `Pending` — `bm25`'s own
/// `NotApplicable` status counts as "not pending" here too, correctly: it was never a checkable axis to begin
/// with, not one still waiting on a run. Together with `three_of_the_six_sparse_entries_carry_the_spec_values`'s
/// `sparse::all().len() == 6`, this covers everything the deleted allowlist test once checked — that exactly six
/// entries exist and none is `Pending` — without a list of exceptions to keep in sync by hand. A flip forgotten
/// for any one entry fails here by name.
#[test]
fn every_registered_sparse_entry_has_already_flipped_past_pending() {
  for d in sparse::all() {
    assert_ne!(d.backends.cpu, Support::Pending, "{}", d.id);
    assert_ne!(d.backends.metal, Support::Pending, "{}", d.id);
    assert_ne!(d.backends.cuda, Support::Pending, "{}", d.id);
    for status in [d.dtypes.f32, d.dtypes.f16, d.dtypes.bf16] {
      assert_ne!(status, Support::Pending, "{}", d.id);
    }
  }
}

/// All six sparse entries carry phase 3, `bm25` included even though it has no golden run of the kind that phase
/// otherwise groups for `fetch phase:3`/CI: it is still the same "wave" of sparse work, and a caller fetching
/// that phase should see it listed even though fetching it downloads nothing (`fetch.rs`'s own tests cover that
/// half). A phase this catalog has never used must return nothing rather than everything, so this also catches a
/// filter that silently ignores its argument.
#[test]
fn by_phase_returns_all_six_entries_for_phase_three_and_none_for_an_unused_phase() {
  assert_eq!(
    sparse::by_phase(3)
      .iter()
      .map(|d| d.id.as_str())
      .collect::<Vec<_>>(),
    vec![
      "prithivida/Splade_PP_en_v1",
      "BAAI/bge-m3",
      "naver/splade-code-06B",
      "jinaai/jina-embeddings-v2-small-en",
      "sentence-transformers/all-MiniLM-L6-v2",
      "Qdrant/bm25",
    ]
  );
  assert!(sparse::by_phase(9).is_empty());
}

/// Phase 3b Part 2's own decision, quoted from the design document: bge-m3's own Metal F16 run clears every
/// non-whitespace fixture at worst 1.2e-3 against a 5e-3 ceiling, so its F16 becomes accelerator-only and
/// `Verified` there; SPLADE's own Metal F16 run misses that same ceiling on two of nine fixtures (6.68e-3,
/// 5.09e-3), so its F16 stays `Unsupported` on every device. The split recovers one model's status, not both.
#[test]
fn bge_m3_sparse_f16_is_accelerator_only_and_splade_f16_stays_unsupported_everywhere() {
  let splade = sparse::lookup("prithivida/Splade_PP_en_v1").expect("registered");
  assert_eq!(splade.dtypes.f16, Support::Unsupported);
  for dtype in [DType::F32, DType::F16, DType::BF16] {
    assert!(
      !sparse::dtype_needs_accelerator(&splade.id, dtype),
      "{dtype:?}"
    );
  }

  let bge_m3 = sparse::lookup("BAAI/bge-m3").expect("registered");
  assert_eq!(bge_m3.dtypes.f16, Support::Verified);
  assert!(sparse::dtype_needs_accelerator(&bge_m3.id, DType::F16));
  for dtype in [DType::F32, DType::BF16] {
    assert!(
      !sparse::dtype_needs_accelerator(&bge_m3.id, dtype),
      "{dtype:?}"
    );
  }

  assert!(!sparse::dtype_needs_accelerator(
    "an-id-the-registry-does-not-carry",
    DType::F16
  ));
}

/// Nothing else in this file pins `naver/splade-code-06B`'s own `dtypes` or `accel_only_dtypes`, unlike the
/// other two entries above: `three_of_the_four_sparse_entries_carry_the_spec_values` stops at family/head/vocab/length/
/// licence/size/phase/weights/gating, and `bge_m3_sparse_f16_is_accelerator_only_and_splade_f16_stays_unsupported_everywhere`
/// names only the other two ids. Without this, a well-meant edit that flipped this entry's `f16` or `bf16` to
/// `Verified` would pass every test in this file and fail only a 36-minute golden run nobody triggers on the CI
/// path this entry is deliberately excluded from (`registry::sparse::NAVER_SPLADE_CODE_06B`'s own comment on its
/// licence).
#[test]
fn splade_code_f16_and_bf16_stay_unsupported_everywhere_and_f32_is_verified() {
  let splade_code = sparse::lookup("naver/splade-code-06B").expect("registered");
  assert_eq!(splade_code.dtypes.f32, Support::Verified);
  assert_eq!(splade_code.dtypes.f16, Support::Unsupported);
  assert_eq!(splade_code.dtypes.bf16, Support::Unsupported);
  for dtype in [DType::F32, DType::F16, DType::BF16] {
    assert!(
      !sparse::dtype_needs_accelerator(&splade_code.id, dtype),
      "{dtype:?}"
    );
  }
}

/// `registry::weights_format`'s third fallback: an id that is nobody's own registered entry, dense or sparse,
/// but is named as a `head_source` (`Qdrant/minicoil-v1` today) still resolves to `Npy` rather than the
/// safetensors default, so `candding-cli fetch Qdrant/minicoil-v1` alone picks the include patterns that
/// repository's own files actually need. An id truly nobody names at all still falls all the way through.
#[test]
fn weights_format_finds_a_head_source_id_that_is_no_entrys_own() {
  assert_eq!(
    crate::registry::weights_format("Qdrant/minicoil-v1"),
    WeightsFormat::Npy
  );
  assert_eq!(
    crate::registry::weights_format("qdrant/minicoil-v1"),
    WeightsFormat::Npy
  );
  assert_eq!(
    crate::registry::weights_format("an-id-nothing-names-at-all"),
    WeightsFormat::Safetensors
  );
}

/// `SparseDescriptor` derives `Serialize`/`Deserialize` the way `ModelDescriptor` does
/// (`descriptor_round_trips_through_json` in `tests/mod.rs` is that test's dense counterpart), which is what lets
/// `candding-cli`'s `describe --json` build this side of its output from the derive alone.
#[test]
fn sparse_descriptor_round_trips_through_json() {
  let descriptor = sparse::lookup("BAAI/bge-m3").unwrap();
  let json = serde_json::to_string(&descriptor).unwrap();
  assert!(json.contains("\"head\":\"m3_linear\""));
  assert!(json.contains("\"weights\":\"pickle\""));
  let back: SparseDescriptor = serde_json::from_str(&json).unwrap();
  assert_eq!(back, descriptor);
}
