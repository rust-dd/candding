//! The full sweep as ordered steps: per repository group, fetch, run its modules, then drop what no later group needs.

use std::collections::BTreeMap;
use std::path::PathBuf;

use candding::DType;
use candding::hub::cache;
use candding::registry;

use crate::non_commercial::is_non_commercial;
use crate::sources::Catalog;
use crate::sources::Module;

/// F32 weights of this many decimal gigabytes or more are not loaded on the 16 GB T4.
pub const F32_CEILING_GB: f32 = 7.0;

/// What the sweep reads of a registry entry.
pub struct Entry {
  pub id: String,
  pub license: String,
  pub size_gb: f32,
  pub default_dtype: DType,
  /// The entry's repository, then a sparse head's own.
  pub repos: Vec<String>,
}

impl Entry {
  pub fn of(catalog: Catalog, id: &str) -> Option<Entry> {
    let entry = |id: String, license: String, size_gb: f32, default_dtype: DType| Entry {
      repos: vec![id.clone()],
      id,
      license,
      size_gb,
      default_dtype,
    };
    match catalog {
      Catalog::Dense => {
        registry::dense::lookup(id).map(|d| entry(d.id, d.license, d.size_gb, d.default_dtype))
      }
      Catalog::Sparse => registry::sparse::lookup(id).map(|d| Entry {
        repos: [d.id.clone()].into_iter().chain(d.head_source).collect(),
        ..entry(d.id, d.license, d.size_gb, DType::F32)
      }),
      Catalog::MultiVector => {
        registry::multi_vector::lookup(id).map(|d| entry(d.id, d.license, d.size_gb, DType::F32))
      }
      Catalog::Rerank => {
        registry::rerank::lookup(id).map(|d| entry(d.id, d.license, d.size_gb, d.default_dtype))
      }
    }
  }

  /// A half-precision default is the checkpoint's own dtype, so its F32 weights are twice the download.
  pub fn f32_gb(&self) -> f32 {
    match self.default_dtype {
      DType::F32 => self.size_gb,
      _ => 2.0 * self.size_gb,
    }
  }
}

pub enum Step {
  Fetch(String),
  Run { module: Module, dtype: DType },
  Skip { module: Module, reason: String },
  Drop(PathBuf),
}

impl Step {
  /// One tab-separated line of the plan `cuda.yml` reads.
  pub fn line(&self) -> String {
    match self {
      Step::Fetch(id) => format!("fetch\t{id}"),
      Step::Run { module, dtype } => format!(
        "run\t{}\t{}\t{}",
        module.binary,
        module.name,
        dtype.as_str().to_uppercase()
      ),
      Step::Skip { module, reason } => {
        format!("skip\t{}\t{}\t{reason}", module.binary, module.name)
      }
      Step::Drop(dir) => format!("drop\t{}", dir.display()),
    }
  }
}

#[derive(Default)]
struct Group {
  size_gb: f32,
  repos: Vec<String>,
  steps: Vec<((Catalog, u8, String), Step)>,
}

fn rank(dtype: DType) -> u8 {
  match dtype {
    DType::F32 => 0,
    DType::F16 => 1,
    _ => 2,
  }
}

/// Every module of a commercially licensed entry, grouped by the entry's repository, smallest group first.
pub fn plan(modules: &[Module]) -> Vec<Step> {
  let mut by_id: BTreeMap<String, Group> = BTreeMap::new();
  for module in modules {
    let entry = Entry::of(module.catalog, &module.id).unwrap_or_else(|| {
      panic!(
        "{}::{} loads {}, which its catalog lacks",
        module.binary, module.name, module.id
      )
    });
    if is_non_commercial(&entry.license) {
      continue;
    }
    let group = by_id.entry(entry.id.clone()).or_default();
    group.size_gb = group.size_gb.max(entry.size_gb);
    for repo in &entry.repos {
      if !group.repos.contains(repo) {
        group.repos.push(repo.clone());
      }
    }
    let dtype = module.dtype.unwrap_or(entry.default_dtype);
    let key = (module.catalog, rank(dtype), module.name.clone());
    let module = module.clone();
    let step = if dtype == DType::F32 && entry.f32_gb() >= F32_CEILING_GB {
      let reason = format!(
        "F32 weights of {:.1} GB, at or over the {F32_CEILING_GB} GB ceiling",
        entry.f32_gb()
      );
      Step::Skip { module, reason }
    } else {
      Step::Run { module, dtype }
    };
    group.steps.push((key, step));
  }
  let mut groups: Vec<Group> = by_id.into_values().collect();
  groups.sort_by(|a, b| a.size_gb.total_cmp(&b.size_gb));
  let repos: Vec<Vec<String>> = groups.iter().map(|group| group.repos.clone()).collect();
  let mut steps = Vec::new();
  for (index, mut group) in groups.into_iter().enumerate() {
    steps.extend(group.repos.iter().cloned().map(Step::Fetch));
    group.steps.sort_by(|a, b| a.0.cmp(&b.0));
    steps.extend(group.steps.into_iter().map(|(_, step)| step));
    let later = &repos[index + 1..];
    let done = group
      .repos
      .iter()
      .filter(|repo| !later.iter().any(|r| r.contains(repo)));
    steps.extend(done.map(|repo| Step::Drop(cache::cache_dir().join(cache::repo_dir_name(repo)))));
  }
  steps
}
