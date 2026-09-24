use candding::SparseComputation;
use candding::registry::sparse;

use crate::commands::common::serde_name;

/// The fields a sparse entry actually has: no `dim`, `pooling`, `normalize` or `default_dtype`, because a sparse
/// head has no separate pooling stage and no dtype the builder picks when the caller names none.
///
/// `computation` prints first among the fields that differ for `Qdrant/bm25`, and a `Computed` entry gets its own
/// rendering for `family`, `vocabulary`, `max length` and `size` rather than the stored values: printing
/// `descriptor.family` unconditionally would read as `None`, and `default_max_length` as `18446744073709551615`,
/// which looks like a bug rather than "no cap the reference imposes." `weights`, `backends` and `dtypes` print their
/// serde names, `no_weights` and `not_applicable`, plus one trailing line naming why they all say the same thing.
pub(super) fn sparse_lines(descriptor: &sparse::SparseDescriptor) -> Vec<String> {
  let computed = descriptor.computation == SparseComputation::Computed;
  let mut lines = vec![
    format!("id: {}", descriptor.id),
    format!("computation: {}", serde_name(descriptor.computation)),
    match descriptor.family {
      Some(family) => format!("family: {}", serde_name(family)),
      None => "family: none (no encoder)".to_string(),
    },
    format!("head: {}", serde_name(descriptor.head)),
  ];
  if computed {
    lines.push("vocabulary: none (hash-indexed, unbounded range)".to_string());
    lines.push("max length: unbounded (the reference does not truncate)".to_string());
  } else {
    lines.push(format!("vocabulary: {}", descriptor.vocab_size));
    lines.push(format!("max length: {}", descriptor.default_max_length));
  }
  lines.push(format!("license: {}", descriptor.license));
  if computed {
    lines.push("size: under 0.01 GB (nothing fetched; compiled into the crate)".to_string());
  } else {
    lines.push(format!("size: {:.2} GB", descriptor.size_gb));
  }
  lines.push(format!("phase: {}", descriptor.phase));
  lines.push(format!("weights: {}", serde_name(descriptor.weights)));
  lines.push(format!("gated: {}", descriptor.gated));
  lines.push(super::backends_line(&descriptor.backends));
  lines.extend(super::dtype_lines(&descriptor.dtype_backends));
  if computed {
    lines.push(
      "note: every backend and dtype above is not applicable, not merely untested — this head has no device and no numeric format anywhere in its own computation".to_string(),
    );
  }
  lines
}
