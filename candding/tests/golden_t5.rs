#[macro_use]
mod support;

use candding::CanddingError;
use candding::DType;
use candding::TextEmbedding;
use support::Tolerance;

golden_dense!(sentence_t5_base, "sentence-transformers/sentence-t5-base");
golden_dense_dtype!(
  sentence_t5_base_f16,
  "sentence-transformers/sentence-t5-base",
  DType::F16
);
golden_dense_dtype!(
  sentence_t5_base_bf16,
  "sentence-transformers/sentence-t5-base",
  DType::BF16
);

golden_dense!(gtr_t5_base, "sentence-transformers/gtr-t5-base");
golden_dense_dtype!(
  gtr_t5_base_f16,
  "sentence-transformers/gtr-t5-base",
  DType::F16
);
golden_dense_dtype!(
  gtr_t5_base_bf16,
  "sentence-transformers/gtr-t5-base",
  DType::BF16
);

#[test]
fn pinned_fixtures_include_the_projection_before_normalization() {
  for id in [
    "sentence-transformers/sentence-t5-base",
    "sentence-transformers/gtr-t5-base",
  ] {
    let reference = support::load_reference(id);
    let pin = reference.meta.revision;
    assert!(pin.len() == 40 && pin.bytes().all(|b| b.is_ascii_hexdigit()));
    let projections = reference.projection.expect("unnormalized Dense outputs");
    assert_eq!(projections.len(), reference.raw.len());
    for (projection, raw) in projections.iter().zip(&reference.raw) {
      assert_eq!(projection.len(), reference.meta.dim);
      assert!(support::max_abs_diff(&support::normalized(projection), raw) < 1e-6);
    }
  }
}
