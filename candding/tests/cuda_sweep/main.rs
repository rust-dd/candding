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
fn every_commercial_entry_runs_each_dtype_the_t4_holds() {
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
    let entry = Entry::of(catalog, &id).unwrap();
    for dtype in [DType::F32, DType::F16, DType::BF16] {
      let fits = plan::too_large(&entry, dtype).is_none();
      assert_eq!(ran(dtype), fits, "{catalog:?} {id} in {dtype:?}");
    }
  }
  assert_eq!(checked, 41 + 6 + 5 + 8 - 4);
}

/// The two ceilings skip ColPali and the 4B models in F32, plus all 8B modules.
#[test]
fn the_t4_skips_only_the_modules_over_its_weight_budgets() {
  let steps = steps();
  for step in &steps {
    if let Step::Skip { dtype, .. } = step {
      let line = step.line();
      let fields: Vec<&str> = line.split('\t').collect();
      assert_eq!(fields.len(), 5, "{line}");
      assert_eq!(fields[3], dtype.as_str().to_uppercase(), "{line}");
      assert!(fields[4].ends_with("GB ceiling"), "{line}");
    }
  }
  let skipped: Vec<(String, String, DType)> = steps
    .into_iter()
    .filter_map(|step| match step {
      Step::Skip { module, dtype, .. } => Some((module.binary, module.name, dtype)),
      _ => None,
    })
    .collect();
  let expected = [
    ("golden_colpali", "colpali_v1_3", DType::F32),
    ("golden_qwen3_4b", "qwen3_4b_f32", DType::F32),
    ("golden_rerank", "qwen3_reranker_4b_f32", DType::F32),
    ("golden_qwen3_8b", "qwen3_8b_f16", DType::F16),
    ("golden_qwen3_8b", "qwen3_8b_bf16", DType::BF16),
    ("golden_rerank", "qwen3_reranker_8b_f16", DType::F16),
    ("golden_rerank", "qwen3_reranker_8b", DType::BF16),
    ("golden_rerank", "qwen3_reranker_8b_bf16", DType::BF16),
  ]
  .map(|(binary, name, dtype)| (binary.to_string(), name.to_string(), dtype));
  assert_eq!(skipped, expected);
  let embedding_8b = Entry::of(Catalog::Dense, "Qwen/Qwen3-Embedding-8B").unwrap();
  assert_eq!(embedding_8b.gb_in(DType::F16), 15.1);
}

#[test]
fn f32_budgets_count_the_expanded_half_precision_checkpoints() {
  let mut over: Vec<String> = registered()
    .into_iter()
    .filter(|(catalog, id, _)| Entry::of(*catalog, id).unwrap().f32_gb() >= plan::F32_CEILING_GB)
    .map(|(_, id, _)| id)
    .collect();
  over.sort();
  let embedding_4b = Entry::of(Catalog::Dense, "Qwen/Qwen3-Embedding-4B").unwrap();
  assert_eq!(embedding_4b.f32_gb(), 16.0);
  let colpali = Entry::of(Catalog::MultiVector, "vidore/colpali-v1.3-merged").unwrap();
  assert_eq!(colpali.f32_gb(), 2. * colpali.size_gb);
  assert_eq!(colpali.gb_in(DType::F16), colpali.size_gb);
  assert_eq!(
    over,
    [
      "Qwen/Qwen3-Embedding-4B",
      "Qwen/Qwen3-Embedding-8B",
      "Qwen/Qwen3-Reranker-4B",
      "Qwen/Qwen3-Reranker-8B",
      "vidore/colpali-v1.3-merged"
    ]
  );
}

#[test]
fn every_module_runs_between_its_repositories_fetch_and_drop() {
  let steps = steps();
  let mut cached: Vec<String> = Vec::new();
  let mut used: Vec<String> = Vec::new();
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
      Step::Run { module, .. } => {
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
          used.push(repo);
        }
      }
      Step::Skip { .. } => {}
      Step::Drop(dir) => {
        let name = dir.file_name().unwrap().to_string_lossy().into_owned();
        let index = cached
          .iter()
          .position(|repo| candding::hub::cache::repo_dir_name(repo) == name)
          .unwrap_or_else(|| panic!("{name} is dropped but was never fetched"));
        let repo = cached.remove(index);
        assert!(
          used.contains(&repo),
          "{repo} is fetched for no module that runs"
        );
        dropped.push(repo);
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
    let in_bf16 = |step: &Step| matches!(step, Step::Run { module, dtype } | Step::Skip { module, dtype, .. } if module.name == name && *dtype == DType::BF16);
    assert!(steps.iter().any(in_bf16), "{name}");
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
