use candding::registry::multi_vector;

/// The fields a multi-vector entry actually has: no `dim`, `pooling` or `normalize` in the dense sense (its own
/// shape is a projection with an input width, an output width and a bias, not one pooled number) and no
/// `vocab_size` (nothing here indexes a shared vocabulary). Split out of `describe/mod.rs` once the dense
/// per-device dtype axis pushed that file at the house 300-line cap; nothing here changed, only moved.
/// `query marker`/`document marker`/`query length` print `-` for `BAAI/bge-m3`, whose own head marks no such
/// contract, rather than a blank line or a `None` that reads as a bug — the same `-` convention `print_dense`
/// already uses for an absent template.
pub(super) fn print_multi_vector(descriptor: &multi_vector::MultiVectorDescriptor) {
  println!("id: {}", descriptor.id);
  println!("family: {:?}", descriptor.family);
  println!("head: {:?}", descriptor.head);
  println!("max length: {}", descriptor.default_max_length);
  println!("keeps classification row: {}", descriptor.keeps_cls_row);
  println!(
    "projection: {} -> {} (bias: {})",
    descriptor.projection_in, descriptor.projection_out, descriptor.projection_bias
  );
  println!("normalize: {}", descriptor.normalize);
  println!("score reduction: {:?}", descriptor.score_reduction);
  println!(
    "query marker: {}",
    descriptor.query_marker.as_deref().unwrap_or("-")
  );
  println!(
    "document marker: {}",
    descriptor.document_marker.as_deref().unwrap_or("-")
  );
  println!(
    "query length: {}",
    descriptor
      .query_length
      .map(|n| n.to_string())
      .unwrap_or_else(|| "-".to_string())
  );
  println!(
    "attends to its own mask tokens: {}",
    descriptor.attends_to_mask_tokens
  );
  println!("license: {}", descriptor.license);
  println!("size: {:.2} GB", descriptor.size_gb);
  println!("phase: {}", descriptor.phase);
  println!("weights: {:?}", descriptor.weights);
  println!("gated: {}", descriptor.gated);
  println!(
    "backends: cpu={:?} metal={:?} cuda={:?}",
    descriptor.backends.cpu, descriptor.backends.metal, descriptor.backends.cuda
  );
  println!(
    "dtypes: f32={:?} f16={:?} bf16={:?}",
    descriptor.dtypes.f32, descriptor.dtypes.f16, descriptor.dtypes.bf16
  );
}
