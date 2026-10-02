//! candding's include-pattern matcher against huggingface_hub's own `filter_repo_objects`, row by row, offline.
//! `just hub-patterns-fixture` regenerates the fixture from the Hub.

use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use candding::WeightsFormat;
use candding::hub::include_patterns;
use candding::hub::pattern;
use candding::registry;
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
  pattern_lists: BTreeMap<String, Vec<String>>,
  repositories: Vec<Repository>,
  cases: Vec<(String, String, bool)>,
}

#[derive(Deserialize)]
struct Repository {
  id: String,
  files: Vec<String>,
  selected: BTreeMap<String, Vec<String>>,
}

fn fixture() -> Fixture {
  let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hub_patterns.json");
  serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn the_fixture_lists_are_candding_s_own() {
  let fixture = fixture();
  for (name, format) in [
    ("safetensors", WeightsFormat::Safetensors),
    ("pickle", WeightsFormat::Pickle),
    ("npy", WeightsFormat::Npy),
  ] {
    assert_eq!(
      fixture.pattern_lists[name],
      include_patterns(format),
      "{name} changed; run `just hub-patterns-fixture`"
    );
  }
}

#[test]
fn every_catalog_repository_has_a_row() {
  let fixture = fixture();
  let rows: BTreeSet<&str> = fixture.repositories.iter().map(|r| r.id.as_str()).collect();
  let sparse = registry::sparse::all();
  let catalog = registry::dense::all()
    .into_iter()
    .map(|d| d.id)
    .chain(sparse.iter().map(|d| d.id.clone()))
    .chain(sparse.iter().filter_map(|d| d.head_source.clone()))
    .chain(registry::multi_vector::all().into_iter().map(|d| d.id))
    .chain(registry::rerank::all().into_iter().map(|d| d.id));
  for id in catalog {
    assert!(
      rows.contains(id.as_str()),
      "{id} has no row; run `just hub-patterns-fixture`"
    );
  }
}

#[test]
fn the_matcher_selects_what_huggingface_hub_selects_from_every_repository() {
  let fixture = fixture();
  let mut rows = 0;
  for repository in &fixture.repositories {
    for (name, expected) in &repository.selected {
      let patterns: Vec<&str> = fixture.pattern_lists[name]
        .iter()
        .map(String::as_str)
        .collect();
      let selected = pattern::select(&patterns, &repository.files);
      assert_eq!(
        selected, *expected,
        "{} with the {name} list",
        repository.id
      );
      rows += 1;
    }
  }
  assert_eq!(
    rows,
    fixture.repositories.len() * fixture.pattern_lists.len()
  );
}

#[test]
fn the_matcher_agrees_on_every_synthetic_case() {
  let fixture = fixture();
  assert!(!fixture.cases.is_empty());
  for (pattern, path, expected) in &fixture.cases {
    assert_eq!(
      pattern::matches(pattern, path),
      *expected,
      "pattern {pattern:?}, path {path:?}"
    );
  }
}
