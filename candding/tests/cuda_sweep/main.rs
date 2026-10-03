//! The plan `cuda.yml`'s full sweep runs on the T4, derived from the golden sources and the registry so that it cannot
//! drift from either; it is written to the file `CANDDING_SWEEP_PLAN` names.

#[path = "../non_commercial/mod.rs"]
mod non_commercial;
mod plan;
mod sources;

use std::env;
use std::fs;

use candding::DType;
use candding::registry;
use candding::registry::Support;
use non_commercial::is_non_commercial;
use plan::Entry;
use plan::Step;
use sources::Catalog;

fn steps() -> Vec<Step> {
  plan::plan(&sources::golden_modules())
}

#[test]
fn writes_the_plan_where_cuda_yml_asks() {
  let lines: Vec<String> = steps().iter().map(Step::line).collect();
  if let Some(path) = env::var_os("CANDDING_SWEEP_PLAN") {
    fs::write(&path, lines.join("\n") + "\n").unwrap();
  }
}

/// Every registered entry with a device axis, as `(catalog, id, licence)`.
fn registered() -> Vec<(Catalog, String, String)> {
  let mut all = Vec::new();
  for d in registry::dense::all() {
    all.push((Catalog::Dense, d.id, d.license, d.backends.cuda));
  }
  for d in registry::sparse::all() {
    all.push((Catalog::Sparse, d.id, d.license, d.backends.cuda));
  }
  for d in registry::multi_vector::all() {
    all.push((Catalog::MultiVector, d.id, d.license, d.backends.cuda));
  }
  for d in registry::rerank::all() {
    all.push((Catalog::Rerank, d.id, d.license, d.backends.cuda));
  }
  all
    .into_iter()
    .filter(|(.., cuda)| *cuda != Support::NotApplicable)
    .map(|(catalog, id, license, _)| (catalog, id, license))
    .collect()
}

fn runs(steps: &[Step], catalog: Catalog, id: &str, dtype: DType) -> bool {
  steps.iter().any(|step| match step {
    Step::Run { module, dtype: ran } => {
      module.catalog == catalog && module.id.eq_ignore_ascii_case(id) && *ran == dtype
    }
    _ => false,
  })
}

#[test]
fn every_commercial_entry_runs_in_f16_and_bf16_and_in_f32_below_the_ceiling() {
  let steps = steps();
  let mut checked = 0;
  for (catalog, id, license) in registered() {
    let ran = |dtype| runs(&steps, catalog, &id, dtype);
    if is_non_commercial(&license) {
      assert!(
        ![DType::F32, DType::F16, DType::BF16].into_iter().any(ran),
        "{catalog:?} {id}"
      );
      continue;
    }
    checked += 1;
    let fits = Entry::of(catalog, &id).unwrap().f32_gb() < plan::F32_CEILING_GB;
    assert_eq!(ran(DType::F32), fits, "{catalog:?} {id} in F32");
    assert!(ran(DType::F16), "{catalog:?} {id} in F16");
    assert!(ran(DType::BF16), "{catalog:?} {id} in BF16");
  }
  assert_eq!(checked, 35 + 5 + 4 + 8 - 3);
}

#[test]
fn f32_is_skipped_for_the_qwen3_4b_and_8b_entries_alone() {
  let mut over: Vec<String> = registered()
    .into_iter()
    .filter(|(catalog, id, _)| Entry::of(*catalog, id).unwrap().f32_gb() >= plan::F32_CEILING_GB)
    .map(|(_, id, _)| id)
    .collect();
  over.sort();
  let embedding_4b = Entry::of(Catalog::Dense, "Qwen/Qwen3-Embedding-4B").unwrap();
  assert_eq!(embedding_4b.f32_gb(), 16.0);
  assert_eq!(
    over,
    [
      "Qwen/Qwen3-Embedding-4B",
      "Qwen/Qwen3-Embedding-8B",
      "Qwen/Qwen3-Reranker-4B",
      "Qwen/Qwen3-Reranker-8B"
    ]
  );
}

#[test]
fn every_module_runs_between_its_repositories_fetch_and_drop() {
  let steps = steps();
  let mut cached: Vec<String> = Vec::new();
  let mut dropped: Vec<String> = Vec::new();
  for step in &steps {
    match step {
      Step::Fetch(repo) => {
        assert!(
          !dropped.contains(repo),
          "{repo} is fetched again after its drop"
        );
        cached.push(repo.clone());
      }
      Step::Run { module, .. } | Step::Skip { module, .. } => {
        let mut repos = vec![Entry::of(module.catalog, &module.id).unwrap().id];
        if module.catalog == Catalog::Sparse {
          repos.extend(registry::sparse::lookup(&module.id).unwrap().head_source);
        }
        for repo in repos {
          assert!(
            cached.contains(&repo),
            "{} runs without {repo}",
            module.name
          );
        }
      }
      Step::Drop(dir) => {
        let name = dir.file_name().unwrap().to_string_lossy().into_owned();
        let index = cached
          .iter()
          .position(|repo| candding::hub::cache::repo_dir_name(repo) == name)
          .unwrap_or_else(|| panic!("{name} is dropped but was never fetched"));
        dropped.push(cached.remove(index));
      }
    }
  }
  assert!(cached.is_empty(), "never dropped: {cached:?}");
}

#[test]
fn a_default_module_runs_its_entry_s_default_dtype_and_a_hand_written_one_its_parent_s() {
  let modules = sources::golden_modules();
  let defaults: Vec<_> = modules
    .iter()
    .filter(|module| module.dtype.is_none())
    .map(|module| (module, Entry::of(module.catalog, &module.id).unwrap()))
    .filter(|(_, entry)| entry.default_dtype == DType::BF16)
    .map(|(module, _)| module.name.as_str())
    .collect();
  assert_eq!(
    defaults,
    ["qwen3_4b", "qwen3_reranker_4b", "qwen3_reranker_8b"]
  );
  let steps = steps();
  for name in defaults {
    let runs_bf16 = |step: &Step| matches!(step, Step::Run { module, dtype } if module.name == name && *dtype == DType::BF16);
    assert!(steps.iter().any(runs_bf16), "{name}");
  }
  for (name, parent) in sources::REUSES {
    let find = |name: &str| modules.iter().find(|module| module.name == name).unwrap();
    let (module, parent) = (find(name), find(parent));
    assert_eq!(
      (&module.binary, module.catalog, &module.id, module.dtype),
      (&parent.binary, parent.catalog, &parent.id, parent.dtype),
      "{name}"
    );
  }
}
