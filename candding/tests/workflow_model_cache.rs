//! `cuda.yml` and `python.yml` restore the model cache `ci.yml` saves instead of keeping a second copy, which holds only
//! while they name the same key; every model `cuda.yml`'s CI set fetches must also be one `ci.yml` fetches.

use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

fn workflow(name: &str) -> String {
  let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
    .join("../.github/workflows")
    .join(name);
  fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn keys(text: &str) -> BTreeSet<&str> {
  text
    .lines()
    .filter_map(|line| line.trim().strip_prefix("key: "))
    .collect()
}

/// Both workflows fetch pinned revisions explicitly. CUDA also loops over the ids it fetches at main.
fn fetched(text: &str) -> BTreeSet<&str> {
  let mut fetched: BTreeSet<_> = text
    .lines()
    .filter_map(|line| line.split_once(" fetch "))
    .filter(|(_, args)| {
      args
        .split_whitespace()
        .next()
        .is_some_and(|id| id.contains('/'))
    })
    .map(|(_, args)| args.trim())
    .collect();
  if let Some((_, list)) = text.split_once("for id in ") {
    let (ids, _) = list.split_once("; do").unwrap();
    fetched.extend(ids.split_whitespace().filter(|word| *word != "\\"));
  }
  fetched
}

#[test]
fn cuda_yml_restores_ci_yml_s_model_cache_and_never_saves_one() {
  let (ci, cuda) = (workflow("ci.yml"), workflow("cuda.yml"));
  assert_eq!(keys(&ci).len(), 1, "{:?}", keys(&ci));
  assert_eq!(keys(&cuda), keys(&ci));
  assert!(!cuda.contains("actions/cache/save") && !cuda.contains("actions/cache@"));
}

#[test]
fn python_yml_restores_ci_yml_s_model_cache_and_never_saves_one() {
  let (ci, python) = (workflow("ci.yml"), workflow("python.yml"));
  assert_eq!(keys(&python), keys(&ci));
  assert!(!python.contains("actions/cache/save") && !python.contains("actions/cache@"));
}

#[test]
fn cuda_yml_fetches_only_models_ci_yml_caches() {
  let (ci, cuda) = (workflow("ci.yml"), workflow("cuda.yml"));
  let (cached, needed) = (fetched(&ci), fetched(&cuda));
  assert!(
    cached.len() >= 10 && !needed.is_empty(),
    "{cached:?} {needed:?}"
  );
  let missing: Vec<_> = needed.difference(&cached).collect();
  assert!(
    missing.is_empty(),
    "cuda.yml fetches {missing:?}, which ci.yml's cache lacks: give those models a cache of cuda.yml's own"
  );
}
