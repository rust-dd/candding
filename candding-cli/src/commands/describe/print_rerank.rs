use candding::registry::rerank;

/// The fields a rerank entry has: no `dim`, `pooling` or `vocab_size`, since its whole output is one number per
/// (query, document) pair. `score activation` says what that number is — `Identity`, a raw logit, or `Sigmoid`,
/// a probability — and `alibi variant` prints the stored value, `none` for an entry that stores none.
pub(super) fn print_rerank(descriptor: &rerank::RerankDescriptor) {
  println!("id: {}", descriptor.id);
  println!("family: {:?}", descriptor.family);
  println!("head: {:?}", descriptor.head);
  println!("score activation: {:?}", descriptor.score_activation);
  println!("pair truncation: {:?}", descriptor.pair_truncation);
  match descriptor.alibi_variant {
    Some(variant) => println!("alibi variant: {variant:?}"),
    None => println!("alibi variant: none"),
  }
  println!("max length: {}", descriptor.default_max_length);
  println!("license: {}", descriptor.license);
  println!("size: {:.2} GB", descriptor.size_gb);
  println!("phase: {}", descriptor.phase);
  println!("weights: {:?}", descriptor.weights);
  println!("gated: {}", descriptor.gated);
  println!(
    "backends: cpu={:?} metal={:?} cuda={:?}",
    descriptor.backends.cpu, descriptor.backends.metal, descriptor.backends.cuda
  );
  println!("dtypes:");
  super::print_dtype_backends(&descriptor.dtype_backends);
}
