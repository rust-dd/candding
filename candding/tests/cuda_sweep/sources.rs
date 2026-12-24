//! The golden modules as `tests/golden_*.rs` declare them: rustfmt keeps every top-level call at column zero.

use std::fs;
use std::path::PathBuf;

use candding::DType;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Catalog {
  Dense,
  Sparse,
  MultiVector,
  Rerank,
}

/// Every macro a golden file calls, its catalog, and whether it takes a dtype or runs the entry's default.
const MACROS: [(&str, Catalog, bool); 15] = [
  ("golden_clip", Catalog::Dense, true),
  ("golden_jina_v3", Catalog::Dense, true),
  ("golden_qwen3_gguf", Catalog::Dense, true),
  ("golden_colpali", Catalog::MultiVector, true),
  ("golden_dense", Catalog::Dense, false),
  ("golden_dense_dtype", Catalog::Dense, true),
  ("golden_dense_dtype_accel", Catalog::Dense, true),
  ("golden_sparse", Catalog::Sparse, false),
  ("golden_sparse_dtype", Catalog::Sparse, true),
  ("golden_multi_vector", Catalog::MultiVector, false),
  ("golden_multi_vector_dtype", Catalog::MultiVector, true),
  ("golden_rerank", Catalog::Rerank, false),
  ("golden_rerank_accel", Catalog::Rerank, false),
  ("golden_rerank_dtype", Catalog::Rerank, true),
  ("golden_rerank_dtype_accel", Catalog::Rerank, true),
];

/// Hand-written modules and the generated module whose model each reuses.
pub const REUSES: [(&str, &str); 1] = [("splade_code_batch_tolerance", "splade_code")];

#[derive(Clone, Debug)]
pub struct Module {
  pub binary: String,
  pub name: String,
  pub catalog: Catalog,
  pub id: String,
  /// `None` for a module that loads the entry's default dtype.
  pub dtype: Option<DType>,
}

/// Every golden module, hand-written ones included, in file order.
pub fn golden_modules() -> Vec<Module> {
  let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests");
  let mut files: Vec<PathBuf> = fs::read_dir(&dir)
    .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
    .map(|entry| entry.unwrap().path())
    .filter(|path| {
      let name = path.file_name().unwrap().to_string_lossy();
      name.starts_with("golden_") && name.ends_with(".rs")
    })
    .collect();
  files.sort();
  assert!(files.len() >= 14, "found {} golden files", files.len());
  let mut modules = Vec::new();
  for path in files {
    let binary = path.file_stem().unwrap().to_string_lossy().into_owned();
    let text = fs::read_to_string(&path).unwrap();
    let found = parse(&binary, &text);
    assert!(!found.is_empty(), "{binary} declares no golden module");
    modules.extend(found);
  }
  modules
}

fn parse(binary: &str, text: &str) -> Vec<Module> {
  let mut generated = Vec::new();
  let mut hand_written = Vec::new();
  let mut lines = text.lines();
  while let Some(line) = lines.next() {
    if let Some(name) = line
      .strip_prefix("mod ")
      .and_then(|rest| rest.strip_suffix(" {"))
    {
      hand_written.push(name.to_string());
    } else if line.starts_with("golden_") {
      let mut call = line.to_string();
      while !call.trim_end().ends_with(");") {
        let next = lines.next();
        call.push(' ');
        call.push_str(next.unwrap_or_else(|| panic!("{binary}: unterminated `{call}`")));
      }
      generated.push(module(binary, &call));
    }
  }
  for name in hand_written {
    let (_, parent) = REUSES
      .iter()
      .find(|(module, _)| *module == name)
      .unwrap_or_else(|| panic!("{binary}::{name} is hand-written: add it to REUSES"));
    let parent = generated
      .iter()
      .find(|module| module.name == *parent)
      .unwrap_or_else(|| panic!("{binary}::{name} reuses {parent}, which {binary} lacks"))
      .clone();
    generated.push(Module { name, ..parent });
  }
  generated
}

fn module(binary: &str, call: &str) -> Module {
  let (name, args) = call.split_once("!(").unwrap_or_else(|| panic!("{call}"));
  let (_, catalog, takes_dtype) = MACROS
    .iter()
    .find(|(known, ..)| *known == name)
    .unwrap_or_else(|| panic!("{binary}: `{name}!` is no known golden macro; add it to MACROS"));
  let args: Vec<&str> = args
    .trim_end()
    .trim_end_matches(");")
    .split(',')
    .map(str::trim)
    .filter(|arg| !arg.is_empty())
    .collect();
  let (module, id, dtype) = match (takes_dtype, args.as_slice()) {
    (false, [module, id]) => (module, id, None),
    (true, [module, id, dtype]) => (module, id, Some(dtype_named(dtype))),
    _ => panic!("{binary}: unexpected arguments in `{call}`"),
  };
  Module {
    binary: binary.to_string(),
    name: module.to_string(),
    catalog: *catalog,
    id: id
      .strip_prefix('"')
      .and_then(|id| id.strip_suffix('"'))
      .unwrap_or_else(|| panic!("{binary}: `{id}` is no string literal"))
      .to_string(),
    dtype,
  }
}

fn dtype_named(path: &str) -> DType {
  match path {
    "DType::F32" => DType::F32,
    "DType::F16" => DType::F16,
    "DType::BF16" => DType::BF16,
    other => panic!("`{other}` is no golden dtype"),
  }
}
