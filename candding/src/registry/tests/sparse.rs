use super::PENDING_ALLOWED;
use crate::models::SparseHead;
use crate::registry::Family;
use crate::registry::Support;
use crate::registry::WeightsFormat;
use crate::registry::sparse;

/// The two entries' shape, quoted verbatim from the design document rather than re-derived, so a typo in either
/// field is caught here rather than only by a numeric mismatch deep inside a golden test's failure message.
/// `default_max_length` is SPLADE's own model limit (`config.json`'s `max_position_embeddings`), deliberately not
/// its published tokenizer's baked-in 128-token truncation — `golden_sparse.rs`'s `long_and_empty_inputs_count_like_the_reference`
/// is what would catch that distinction going stale.
#[test]
fn the_two_sparse_entries_carry_the_spec_values() {
  let splade = sparse::lookup("prithivida/Splade_PP_en_v1").expect("registered");
  assert_eq!(splade.family, Family::Bert);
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
  assert_eq!(bge_m3.family, Family::XlmRoberta);
  assert_eq!(bge_m3.head, SparseHead::M3Linear);
  assert_eq!(bge_m3.vocab_size, 250002);
  assert_eq!(bge_m3.default_max_length, 8192);
  assert_eq!(bge_m3.license, "MIT");
  assert_eq!(bge_m3.size_gb, 2.27);
  assert_eq!(bge_m3.phase, 3);
  assert_eq!(bge_m3.weights, WeightsFormat::Pickle);
  assert!(!bge_m3.gated);

  assert_eq!(sparse::all().len(), 2);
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

/// The dense registry's own rule (`no_status_is_pending_after_phase_two_landed`) never allows `Pending` to reach
/// a commit; a sparse entry's metadata can land before the golden run that proves it, so `PENDING_ALLOWED` names
/// the ids that rule does not cover. An id outside that list left `Pending` here means a golden run was never
/// made, or its flip was forgotten — this is the general form of the check, not specific to today's two entries.
#[test]
fn no_sparse_status_is_pending_unless_named_in_pending_allowed() {
  for d in sparse::all() {
    if PENDING_ALLOWED.contains(&d.id.as_str()) {
      continue;
    }
    assert_ne!(d.backends.cpu, Support::Pending, "{}", d.id);
    assert_ne!(d.backends.metal, Support::Pending, "{}", d.id);
    assert_ne!(d.backends.cuda, Support::Pending, "{}", d.id);
    for status in [d.dtypes.f32, d.dtypes.f16, d.dtypes.bf16] {
      assert_ne!(status, Support::Pending, "{}", d.id);
    }
  }
}

/// `PENDING_ALLOWED` would silently skip both of today's entries in the test above, since both are named in it —
/// so this proves, unconditionally and regardless of that allowance, that the golden runs this commit made
/// really did flip both entries past `Pending`. A flip forgotten for one entry fails here by name.
#[test]
fn both_registered_sparse_entries_have_already_flipped_past_pending() {
  for d in sparse::all() {
    assert_ne!(d.backends.cpu, Support::Pending, "{}", d.id);
    assert_ne!(d.backends.metal, Support::Pending, "{}", d.id);
    assert_ne!(d.backends.cuda, Support::Pending, "{}", d.id);
    for status in [d.dtypes.f32, d.dtypes.f16, d.dtypes.bf16] {
      assert_ne!(status, Support::Pending, "{}", d.id);
    }
  }
}
