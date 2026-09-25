//! The committed reference descriptors under `scripts/rerank/`, which `just golden-rerank` hands the generator,
//! against the registry. The generator writes a fixture from its descriptor and `assert_registry_matches` checks
//! that fixture only when a golden module loads it, so a descriptor that drifted from the registry would first
//! surface as a failed or silently different regeneration; the tests below catch it in the default run, and check
//! that each committed fixture records the reference route its descriptor names.

use std::fs;
use std::path::Path;
use std::path::PathBuf;

/// The fields a descriptor shares with `RerankDescriptor`, each compared in its serialized form.
const SHARED_FIELDS: [&str; 5] = [
  "id",
  "default_max_length",
  "score_activation",
  "input",
  "head",
];

fn descriptors_dir() -> PathBuf {
  PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../scripts/rerank")
}

fn descriptor_path(id: &str) -> PathBuf {
  descriptors_dir().join(format!("{}.json", id.replace('/', "__")))
}

fn read_descriptor(path: &Path) -> serde_json::Value {
  let text = fs::read_to_string(path).unwrap_or_else(|err| panic!("{}: {err}", path.display()));
  serde_json::from_str(&text).unwrap_or_else(|err| panic!("{}: {err}", path.display()))
}

fn assert_agrees(path: &Path, committed: &serde_json::Value, id: &str) {
  let descriptor = candding::registry::rerank::lookup(id).expect("registered");
  let registered = serde_json::to_value(&descriptor).expect("RerankDescriptor serializes");
  for field in SHARED_FIELDS {
    assert_eq!(
      committed[field],
      registered[field],
      "{}: {field:?} differs from the registry's own value for {id}",
      path.display()
    );
  }
}

/// Every registered reranker has a descriptor, and each shared field is the registry's own serialization.
#[test]
fn every_registered_reranker_has_a_descriptor_that_agrees_with_it() {
  for descriptor in candding::registry::rerank::all() {
    let path = descriptor_path(&descriptor.id);
    assert_agrees(&path, &read_descriptor(&path), &descriptor.id);
  }
}

/// The route a committed fixture's reference ran through is the one its descriptor names without the `check` that
/// proved it: `{"kind": "plain"}` when the descriptor names none, which a fixture generated before routes were
/// recorded leaves out. A descriptor with no fixture yet has nothing to compare.
#[test]
fn every_committed_fixture_records_the_route_its_descriptor_names() {
  let mut compared = 0;
  for file in fs::read_dir(descriptors_dir()).expect("scripts/rerank") {
    let path = file.expect("a directory entry").path();
    let committed = read_descriptor(&path);
    let id = committed["id"].as_str().expect("a string id");
    let meta_path = super::super::super::fixture_dir(id).join("rerank_meta.json");
    let Ok(text) = fs::read_to_string(&meta_path) else {
      continue;
    };
    let meta: serde_json::Value = serde_json::from_str(&text).expect("rerank_meta.json parses");
    let mut route = committed
      .get("reference_route")
      .cloned()
      .unwrap_or_else(|| serde_json::json!({"kind": "plain"}));
    route
      .as_object_mut()
      .expect("a route object")
      .remove("check");
    let recorded = meta
      .get("reference_route")
      .cloned()
      .unwrap_or_else(|| serde_json::json!({"kind": "plain"}));
    assert_eq!(
      recorded,
      route,
      "{}: the fixture's reference_route differs from {}'s",
      meta_path.display(),
      path.display()
    );
    compared += 1;
  }
  assert!(compared >= candding::registry::rerank::all().len());
}

/// Every descriptor file is named after the id it carries, and one whose id is registered agrees with the entry.
/// A descriptor may land before its entry, as the reference it generates must exist before the golden run that
/// registers the entry.
#[test]
fn every_descriptor_file_is_named_after_its_id_and_agrees_once_registered() {
  let mut seen = 0;
  for file in fs::read_dir(descriptors_dir()).expect("scripts/rerank") {
    let path = file.expect("a directory entry").path();
    let committed = read_descriptor(&path);
    let id = committed["id"].as_str().expect("a string id");
    assert_eq!(path, descriptor_path(id), "{id}");
    if candding::registry::rerank::lookup(id).is_some() {
      assert_agrees(&path, &committed, id);
    }
    seen += 1;
  }
  assert!(seen >= candding::registry::rerank::all().len());
}
