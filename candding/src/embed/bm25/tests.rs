use super::*;
use crate::registry::Support;
use crate::registry::WeightsFormat;
use crate::registry::sparse::SparseComputation;

/// End to end through the real builder and the real compiled-in stopword list — not `models::sparse::bm25`'s own
/// pipeline tests reaching in directly, which already cover the text-processing rules in depth. This is the
/// wiring test: does `Bm25TextEmbedding::builder().build()` actually produce something that embeds text.
#[test]
fn the_builder_produces_a_working_embedder() {
  let model = Bm25TextEmbedding::builder().build();
  let rows = model.embed(&["The quick brown fox jumps over the lazy dog."]);
  assert_eq!(rows.len(), 1);
  assert_eq!(
    rows[0].len(),
    6,
    "six surviving stems, measured against the reference"
  );
}

/// The descriptor a caller gets back names the shape this milestone decided on: no family, no weights, no
/// device or dtype status that would read as a real check having run, and `computation` naming the reason why.
#[test]
fn the_descriptor_reports_no_encoder_no_weights_and_no_device_or_dtype_status() {
  let model = Bm25TextEmbedding::builder().build();
  let descriptor = model.descriptor();
  assert_eq!(descriptor.id, "Qdrant/bm25");
  assert_eq!(descriptor.family, None);
  assert_eq!(descriptor.weights, WeightsFormat::NoWeights);
  assert_eq!(descriptor.computation, SparseComputation::Computed);
  assert_eq!(descriptor.backends.cpu, Support::NotApplicable);
  assert_eq!(descriptor.backends.metal, Support::NotApplicable);
  assert_eq!(descriptor.backends.cuda, Support::NotApplicable);
  for row in [
    descriptor.dtype_backends.f32,
    descriptor.dtype_backends.f16,
    descriptor.dtype_backends.bf16,
  ] {
    assert_eq!(row, crate::registry::BackendSupport::not_applicable());
  }
}

/// The query path weighs every unique stem uniformly; the passage path scales by term frequency. A word repeated
/// three times in one document must produce two different embeddings across the two methods, not the same one
/// called twice.
#[test]
fn embed_and_embed_query_diverge_on_a_repeated_word() {
  let model = Bm25TextEmbedding::builder().build();
  let passage = &model.embed(&["dog dog dog cat"])[0];
  let query = &model.embed_query(&["dog dog dog cat"])[0];
  assert_eq!(passage.len(), 2);
  assert_eq!(query.len(), 2);
  assert_ne!(passage.values, query.values);
  assert!(
    query.values.iter().all(|&v| v == 1.0),
    "every query weight is exactly 1.0"
  );
}

/// An empty batch and a batch of one empty string are both handled without a device, a tensor or a zero-length
/// buffer anywhere — the exact hazard `embed::sparse::SparseTextEmbedding::embed_chunk`'s own doc comment
/// documents for the neural pipeline on Metal, and one this pipeline cannot hit at all, having no device to hit
/// it on.
#[test]
fn empty_inputs_produce_empty_rows_without_a_device_of_any_kind() {
  let model = Bm25TextEmbedding::builder().build();
  let none: [&str; 0] = [];
  assert!(model.embed(&none).is_empty());
  let one_empty = model.embed(&[""]);
  assert_eq!(one_empty.len(), 1);
  assert!(one_empty[0].is_empty());
}
