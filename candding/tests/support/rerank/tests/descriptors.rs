//! A descriptor that drifted from the registry would surface only at regeneration; these catch it in the default run.

use std::fs;
use std::path::Path;
use std::path::PathBuf;

const SHARED_FIELDS: [&str; 5] = [
  "id",
  "default_max_length",
  "score_activation",
  "input",
  "head",
];

pub(super) fn descriptors_dir() -> PathBuf {
  PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../scripts/rerank")
}

fn descriptor_path(id: &str) -> PathBuf {
  descriptors_dir().join(format!("{}.json", id.replace('/', "__")))
}

pub(super) fn read_descriptor(path: &Path) -> serde_json::Value {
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

#[test]
fn every_registered_reranker_has_a_descriptor_that_agrees_with_it() {
  for descriptor in candding::registry::rerank::all() {
    let path = descriptor_path(&descriptor.id);
    assert_agrees(&path, &read_descriptor(&path), &descriptor.id);
  }
}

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
    let meta = super::parse_rerank_meta(&meta_path.display().to_string(), &text);
    let mut route = committed
      .get("reference_route")
      .cloned()
      .unwrap_or_else(|| serde_json::json!({"kind": "plain"}));
    route
      .as_object_mut()
      .expect("a route object")
      .remove("check");
    assert_eq!(
      meta.reference_route,
      route,
      "{}: the fixture's reference_route differs from {}'s",
      meta_path.display(),
      path.display()
    );
    compared += 1;
  }
  assert!(compared >= candding::registry::rerank::all().len());
}

#[test]
fn a_meta_without_a_reference_route_fails_naming_the_fixture() {
  let mut meta: serde_json::Value =
    serde_json::from_str(&super::meta_json(Some(super::HALF))).unwrap();
  meta
    .as_object_mut()
    .unwrap()
    .remove("reference_route")
    .expect("reference_route");
  let text = meta.to_string();
  let message = super::panic_message(|| super::parse_rerank_meta(super::FIXTURE, &text));
  assert!(message.contains(super::FIXTURE), "{message}");
  assert!(
    message.contains("missing field `reference_route`"),
    "{message}"
  );
}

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
