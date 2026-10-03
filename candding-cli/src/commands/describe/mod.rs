use anyhow::Context;
use anyhow::Result;
use candding::ModelDescriptor;
use candding::registry;
use candding::registry::multi_vector;
use candding::registry::rerank;
use candding::registry::sparse;
use print_multi_vector::multi_vector_lines;
use print_rerank::rerank_lines;
use print_sparse::sparse_lines;
use serde_json::Value;

use crate::cli::DescribeArgs;
use crate::commands::common::serde_name;

mod print_multi_vector;
mod print_rerank;
mod print_sparse;

/// One optional hit per catalog, since one id such as `BAAI/bge-m3` sits in several.
struct Resolved {
  dense: Option<ModelDescriptor>,
  sparse: Option<sparse::SparseDescriptor>,
  multi_vector: Option<multi_vector::MultiVectorDescriptor>,
  rerank: Option<rerank::RerankDescriptor>,
}

impl Resolved {
  fn is_empty(&self) -> bool {
    self.dense.is_none()
      && self.sparse.is_none()
      && self.multi_vector.is_none()
      && self.rerank.is_none()
  }
}

fn resolve(id: &str) -> Option<Resolved> {
  let resolved = Resolved {
    dense: registry::dense::lookup(id),
    sparse: sparse::lookup(id),
    multi_vector: multi_vector::lookup(id),
    rerank: rerank::lookup(id),
  };
  if resolved.is_empty() {
    None
  } else {
    Some(resolved)
  }
}

fn not_registered(id: &str) -> String {
  format!(
    "`{id}` is not in the dense, sparse, multi-vector or rerank registry; run `candding list-models` to see every registered model"
  )
}

pub fn run(args: DescribeArgs) -> Result<()> {
  let resolved = resolve(&args.model).with_context(|| not_registered(&args.model))?;
  if args.json {
    return print_json(&resolved);
  }
  for line in text_lines(&resolved) {
    println!("{line}");
  }
  Ok(())
}

/// The first present of dense, sparse, multi-vector and rerank sits at the top level, each other under its own key:
/// `just golden` pipes this into `gen_reference.py`, which reads the dense fields at the top level.
fn describe_json(resolved: &Resolved) -> Result<Value> {
  let hits = [
    ("dense", resolved.dense.as_ref().map(serde_json::to_value)),
    ("sparse", resolved.sparse.as_ref().map(serde_json::to_value)),
    (
      "multi_vector",
      resolved.multi_vector.as_ref().map(serde_json::to_value),
    ),
    ("rerank", resolved.rerank.as_ref().map(serde_json::to_value)),
  ];
  let mut present = Vec::new();
  for (key, value) in hits {
    if let Some(value) = value {
      present.push((key, value?));
    }
  }
  let mut present = present.into_iter();
  let (_, base) = present
    .next()
    .expect("resolve() only returns Some when at least one lookup hit");
  let Value::Object(mut map) = base else {
    unreachable!(
      "every descriptor derives Serialize as a struct, which always serializes to an object"
    )
  };
  for (key, value) in present {
    map.insert(key.to_string(), value);
  }
  Ok(Value::Object(map))
}

fn print_json(resolved: &Resolved) -> Result<()> {
  println!(
    "{}",
    serde_json::to_string_pretty(&describe_json(resolved)?)?
  );
  Ok(())
}

fn text_lines(resolved: &Resolved) -> Vec<String> {
  let sections: Vec<(&str, Vec<String>)> = [
    ("dense:", resolved.dense.as_ref().map(dense_lines)),
    ("sparse:", resolved.sparse.as_ref().map(sparse_lines)),
    (
      "multi-vector:",
      resolved.multi_vector.as_ref().map(multi_vector_lines),
    ),
    ("rerank:", resolved.rerank.as_ref().map(rerank_lines)),
  ]
  .into_iter()
  .filter_map(|(heading, lines)| lines.map(|lines| (heading, lines)))
  .collect();
  let label = sections.len() > 1;
  let mut out = Vec::new();
  for (heading, lines) in sections {
    if label {
      out.push(heading.to_string());
    }
    out.extend(lines);
  }
  out
}

fn dense_lines(descriptor: &ModelDescriptor) -> Vec<String> {
  let mut lines = vec![
    format!("id: {}", descriptor.id),
    format!("family: {}", serde_name(descriptor.family)),
    format!("dim: {}", descriptor.dim),
    format!("pooling: {}", serde_name(descriptor.pooling)),
    format!("normalize: {}", descriptor.normalize),
    format!(
      "layer norm after pooling: {}",
      descriptor.layer_norm_after_pooling
    ),
    format!("max length: {}", descriptor.default_max_length),
    format!(
      "query template: {}",
      descriptor.query_template.as_deref().unwrap_or("-")
    ),
    format!(
      "passage template: {}",
      descriptor.passage_template.as_deref().unwrap_or("-")
    ),
    format!("license: {}", descriptor.license),
    format!("size: {:.2} GB", descriptor.size_gb),
    format!("phase: {}", descriptor.phase),
    backends_line(&descriptor.backends),
    format!("default dtype: {}", descriptor.default_dtype.as_str()),
  ];
  lines.extend(dtype_lines(&descriptor.dtype_backends));
  lines
}

fn backends_line(backends: &candding::BackendSupport) -> String {
  format!(
    "backends: cpu={} metal={} cuda={}",
    serde_name(backends.cpu),
    serde_name(backends.metal),
    serde_name(backends.cuda)
  )
}

fn dtype_lines(dtype_backends: &candding::DtypeBackendSupport) -> Vec<String> {
  let mut lines = vec!["dtypes:".to_string()];
  for (name, row) in [
    ("f32", dtype_backends.f32),
    ("f16", dtype_backends.f16),
    ("bf16", dtype_backends.bf16),
  ] {
    lines.push(format!(
      "  {name}: cpu={} metal={} cuda={}",
      serde_name(row.cpu),
      serde_name(row.metal),
      serde_name(row.cuda)
    ));
  }
  lines
}

#[cfg(test)]
mod tests;
