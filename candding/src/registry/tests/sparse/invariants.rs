//! Checks that hold over every registered sparse entry at once, rather than pinning one id's own field values —
//! split out of the parent module once `sparse.rs` itself crossed the house 300-line cap, the same reason
//! `registry::sparse` is one file per entry rather than one file for the whole catalog.

use crate::registry::Support;
use crate::registry::WeightsFormat;
use crate::registry::sparse;
use crate::registry::sparse::SparseComputation;
use crate::registry::sparse::SparseDescriptor;

/// All nine per-device dtype cells of one entry.
fn dtype_cells(d: &SparseDescriptor) -> impl Iterator<Item = Support> {
  [
    d.dtype_backends.f32,
    d.dtype_backends.f16,
    d.dtype_backends.bf16,
  ]
  .into_iter()
  .flat_map(|row| [row.cpu, row.metal, row.cuda])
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
    for status in dtype_cells(&d) {
      assert_ne!(status, Support::Pending, "{}", d.id);
    }
  }
}

/// Ties `Support::NotApplicable` to the three other fields that must agree an entry has no device or dtype axis
/// at all: `computation == Computed`, `family.is_none()` and `weights == NoWeights`. Without this, a future entry
/// with a real encoder could spell an unmeasured device `NotApplicable` rather than `Pending`, and neither
/// `bm25_is_a_computed_entry_with_no_encoder_weights_or_device_or_dtype_status` (pinned to one id) nor
/// `every_registered_sparse_entry_has_already_flipped_past_pending` (which only rules out `Pending`) would catch it.
#[test]
fn not_applicable_status_agrees_with_computation_family_and_weights_on_every_entry() {
  for d in sparse::all() {
    let any_not_applicable = [d.backends.cpu, d.backends.metal, d.backends.cuda]
      .into_iter()
      .chain(dtype_cells(&d))
      .any(|status| status == Support::NotApplicable);

    assert_eq!(
      any_not_applicable,
      d.computation == SparseComputation::Computed,
      "{}: NotApplicable must imply Computed, and vice versa",
      d.id
    );
    assert_eq!(
      any_not_applicable,
      d.family.is_none(),
      "{}: NotApplicable must imply family == None, and vice versa",
      d.id
    );
    assert_eq!(
      any_not_applicable,
      d.weights == WeightsFormat::NoWeights,
      "{}: NotApplicable must imply weights == NoWeights, and vice versa",
      d.id
    );
  }
}
