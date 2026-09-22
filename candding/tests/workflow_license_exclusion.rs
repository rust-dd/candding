//! A machine check for the convention `.superpowers/sdd/phase-4b-review.md` (M5) found was only hand-kept over two
//! YAML files: a non-commercial catalog entry must never be named in `.github/workflows/ci.yml` or `metal.yml`,
//! since neither workflow's own model-fetching or golden-test steps check a licence before running — nothing in
//! either file would refuse to download and score a non-commercial checkpoint's weights on every push if one were
//! ever added there. Scans every dense, sparse and multi-vector entry (`registry::all`/`registry::sparse::all`/
//! `registry::multi_vector::all`), not only the two non-commercial ones registered today, so a future entry (the
//! roadmap already names `jinaai/jina-embeddings-v3` and `jinaai/jina-reranker-v2-base-multilingual`) is covered
//! the moment it is registered, with no second place to remember to update. Offline and feature-free: both files
//! are read from disk and the registry needs no network, so this runs in `cargo test --workspace` on every push.

use std::fs;
use std::path::PathBuf;

use candding::registry;

/// `"non-commercial"` (case-insensitive) or a `-nc-`/`-nc` segment — matches both licence strings this catalog
/// carries today (`"CC-BY-NC-4.0"`, `"NAVER Non-Commercial (Splade-Code)"`) by their shared convention rather than
/// by hardcoding either literal, so a differently-worded future non-commercial licence that follows either
/// convention is still caught without editing this function.
fn is_non_commercial(license: &str) -> bool {
  let lower = license.to_lowercase();
  lower.contains("non-commercial") || lower.contains("-nc-") || lower.ends_with("-nc")
}

fn workflow_text(name: &str) -> String {
  let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
    .join("..")
    .join(".github/workflows")
    .join(name);
  fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

#[test]
fn non_commercial_entries_are_named_in_no_workflow_file() {
  let ci = workflow_text("ci.yml");
  let metal = workflow_text("metal.yml");
  let mut checked_total = 0;
  let mut checked_non_commercial = 0;
  // A closure rather than a free function so `ci`/`metal`/the two counters stay local to this one test.
  let mut check = |id: &str, license: &str| {
    checked_total += 1;
    if !is_non_commercial(license) {
      return;
    }
    checked_non_commercial += 1;
    assert!(
      !ci.contains(id),
      "{id} is non-commercial ({license}) and must not be named in .github/workflows/ci.yml"
    );
    assert!(
      !metal.contains(id),
      "{id} is non-commercial ({license}) and must not be named in .github/workflows/metal.yml"
    );
  };
  for descriptor in registry::all() {
    check(&descriptor.id, &descriptor.license);
  }
  for descriptor in registry::sparse::all() {
    check(&descriptor.id, &descriptor.license);
  }
  for descriptor in registry::multi_vector::all() {
    check(&descriptor.id, &descriptor.license);
  }
  assert!(
    checked_non_commercial >= 2,
    "expected at least the two known non-commercial entries (naver/splade-code-06B, \
     jinaai/jina-colbert-v2) to be found and checked; found {checked_non_commercial} of \
     {checked_total} total registered entries — this guard is inert if that count ever drops to 0"
  );
}
