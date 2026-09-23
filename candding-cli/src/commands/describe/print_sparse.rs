use candding::SparseComputation;
use candding::registry::sparse;

/// The fields a sparse entry actually has: no `dim`, `pooling`, `normalize` or `default_dtype`, because a
/// sparse head has no separate pooling stage and no dtype the builder picks when the caller names none. Split
/// out of `describe/mod.rs` once the dense per-device dtype axis pushed that file at the house 300-line cap. The
/// dtype lines are the dense section's own `print_dtype_backends`, one per dtype broken down by device.
///
/// `computation` prints first among the fields that differ for `Qdrant/bm25`, and a `Computed` entry gets its
/// own rendering for `family`, `vocabulary`, `max length` and `size` rather than the same format string as every
/// `Encoded` entry: printing `descriptor.family` unconditionally would read as `None`, a value with no plainer
/// meaning than "no encoder" only to someone who already knows this crate's own schema; printing `default_max_length`
/// unconditionally would read as `18446744073709551615`, which looks like a bug rather than "no cap the reference
/// imposes." `weights`, `backends` and `dtypes` need no such rewriting: `NoWeights` and `NotApplicable` already
/// read as what they mean without a caller needing to already know this schema, so those three keep the same
/// `{:?}` every other entry uses, plus one trailing line naming why they all say the same thing here.
pub(super) fn print_sparse(descriptor: &sparse::SparseDescriptor) {
  println!("id: {}", descriptor.id);
  println!("computation: {:?}", descriptor.computation);
  match descriptor.family {
    Some(family) => println!("family: {family:?}"),
    None => println!("family: none (no encoder)"),
  }
  println!("head: {:?}", descriptor.head);
  if descriptor.computation == SparseComputation::Computed {
    println!("vocabulary: none (hash-indexed, unbounded range)");
    println!("max length: unbounded (the reference does not truncate)");
  } else {
    println!("vocabulary: {}", descriptor.vocab_size);
    println!("max length: {}", descriptor.default_max_length);
  }
  println!("license: {}", descriptor.license);
  if descriptor.computation == SparseComputation::Computed {
    println!("size: under 0.01 GB (nothing fetched; compiled into the crate)");
  } else {
    println!("size: {:.2} GB", descriptor.size_gb);
  }
  println!("phase: {}", descriptor.phase);
  println!("weights: {:?}", descriptor.weights);
  println!("gated: {}", descriptor.gated);
  println!(
    "backends: cpu={:?} metal={:?} cuda={:?}",
    descriptor.backends.cpu, descriptor.backends.metal, descriptor.backends.cuda
  );
  println!("dtypes:");
  super::print_dtype_backends(&descriptor.dtype_backends);
  if descriptor.computation == SparseComputation::Computed {
    println!(
      "note: every backend and dtype above is not applicable, not merely untested — this head has no device and no numeric format anywhere in its own computation"
    );
  }
}
