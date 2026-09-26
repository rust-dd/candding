use super::*;

/// `models::sparse::splade`'s own `CHUNK` doc computes the memory case for this default; this only has to prove
/// the builder actually starts there rather than at the dense pipeline's 32.
#[test]
fn default_batch_size_is_eight() {
  let builder = SparseTextEmbedding::builder("org/unregistered");
  assert_eq!(builder.batch_size, 8);
}
