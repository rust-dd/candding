//! The helpers' own tests; the module's callers are the golden suites.

use super::*;

/// Every field the generator learned after a fixture was written needs a serde default, or the fixtures on disk
/// stop parsing and the golden suites fail on a file nobody touched. The fixtures here predate the two
/// tokenizer-pin fields and are the case that proves it: they parse, and they answer `None` rather than claiming a
/// measurement nobody made.
#[test]
fn every_fixture_meta_parses_with_the_fields_it_carries() {
  let mut seen = 0;
  for entry in fs::read_dir(fixtures()).expect("fixtures") {
    let dir = entry.expect("entry").path();
    if !dir.join("reference.safetensors").is_file() {
      continue;
    }
    let path = dir.join("meta.json");
    let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let meta: Meta =
      serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert!(
      meta.dim > 0 && !meta.model_id.is_empty(),
      "{}",
      path.display()
    );
    assert_eq!(
      meta.tokenizer_normalizer_differed.is_some(),
      meta.tokenizer_pre_tokenizer_differed.is_some(),
      "{}: the generator measures both stages or neither",
      path.display()
    );
    seen += 1;
  }
  assert!(seen >= 20, "only {seen} fixtures found");
}

#[test]
fn spearman_handles_ties_like_scipy() {
  let a = [1.0, 2.0, 2.0, 4.0];
  let b = [1.0, 3.0, 2.0, 4.0];
  assert!((spearman(&a, &b) - 0.9486833).abs() < 1e-6);
  assert!((spearman(&a, &a) - 1.0).abs() < 1e-12);
}
