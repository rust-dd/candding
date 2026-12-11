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

/// Weights of this many decimal gigabytes or more in a module's own dtype load on the T4 and leave the forward pass
/// no room: both 8B checkpoints ran out of memory in F16, at 15.1 and 16.4 GB.
pub const T4_CEILING_GB: f32 = 12.0;

/// What the sweep reads of a registry entry.
pub struct Entry {
  pub id: String,
  pub license: String,
  pub size_gb: f32,
  pub default_dtype: DType,
  checkpoint_dtype: DType,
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
      checkpoint_dtype: default_dtype,
    };
    match catalog {
      Catalog::Dense => {
        registry::dense::lookup(id).map(|d| entry(d.id, d.license, d.size_gb, d.default_dtype))
      }
      Catalog::Sparse => registry::sparse::lookup(id).map(|d| Entry {
        repos: [d.id.clone()].into_iter().chain(d.head_source).collect(),
        ..entry(d.id, d.license, d.size_gb, DType::F32)
      }),
      Catalog::MultiVector => registry::multi_vector::lookup(id).map(|d| Entry {
        checkpoint_dtype: if d.family == candding::Family::ColPali {
          DType::BF16
        } else {
          DType::F32
        },
        ..entry(d.id, d.license, d.size_gb, d.default_dtype)
      }),
      Catalog::Rerank => {
        registry::rerank::lookup(id).map(|d| entry(d.id, d.license, d.size_gb, d.default_dtype))
      }
    }
  }

  /// Half-precision checkpoint tensors occupy twice their on-disk size when loaded in F32.
  pub fn f32_gb(&self) -> f32 {
    match self.checkpoint_dtype {
      DType::F32 => self.size_gb,
      _ => 2.0 * self.size_gb,
    }
  }

  pub fn gb_in(&self, dtype: DType) -> f32 {
    match dtype {
      DType::F32 => self.f32_gb(),
      _ => self.f32_gb() / 2.0,
    }
  }
}

/// Why the T4 cannot hold a module's weights in `dtype`, or `None` when it can.
pub fn too_large(entry: &Entry, dtype: DType) -> Option<String> {
  if dtype == DType::F32 && entry.f32_gb() >= F32_CEILING_GB {
    let gb = entry.f32_gb();
    return Some(format!(
      "F32 weights of {gb:.1} GB, at or over the {F32_CEILING_GB} GB ceiling"
    ));
  }
  let gb = entry.gb_in(dtype);
  (gb >= T4_CEILING_GB).then(|| {
    let name = dtype.as_str().to_uppercase();
    format!("{name} weights of {gb:.1} GB, at or over the {T4_CEILING_GB} GB ceiling")
  })
}

pub enum Step {
  Fetch(String),
  Run {
    module: Module,
    dtype: DType,
  },
  Skip {
    module: Module,
    dtype: DType,
    reason: String,
  },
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
      Step::Skip {
        module,
        dtype,
        reason,
      } => format!(
        "skip\t{}\t{}\t{}\t{reason}",
        module.binary,
        module.name,
        dtype.as_str().to_uppercase()
      ),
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
    let step = match too_large(&entry, dtype) {
      Some(reason) => Step::Skip {
        module,
        dtype,
        reason,
      },
      None => Step::Run { module, dtype },
    };
    group.steps.push((key, step));
  }
  let mut groups: Vec<Group> = by_id.into_values().collect();
  groups.sort_by(|a, b| a.size_gb.total_cmp(&b.size_gb));
  // A group whose every module is skipped downloads nothing.
  let fetched: Vec<Vec<String>> = groups
    .iter()
    .map(|group| {
      let runs = group
        .steps
        .iter()
        .any(|(_, step)| matches!(step, Step::Run { .. }));
      if runs {
        group.repos.clone()
      } else {
        Vec::new()
      }
    })
    .collect();
  let mut steps = Vec::new();
  for (index, mut group) in groups.into_iter().enumerate() {
    steps.extend(fetched[index].iter().cloned().map(Step::Fetch));
    group.steps.sort_by(|a, b| a.0.cmp(&b.0));
    steps.extend(group.steps.into_iter().map(|(_, step)| step));
    let later = &fetched[index + 1..];
    let done = fetched[index]
      .iter()
      .filter(|repo| !later.iter().any(|r| r.contains(repo)));
    steps.extend(done.map(|repo| Step::Drop(cache::cache_dir().join(cache::repo_dir_name(repo)))));
  }
  steps
}
