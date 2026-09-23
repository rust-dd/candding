use anyhow::Context;
use anyhow::Result;
use candding::ModelDescriptor;
use candding::registry;
use candding::registry::multi_vector;
use candding::registry::rerank;
use candding::registry::sparse;
use print_multi_vector::print_multi_vector;
use print_rerank::print_rerank;
use print_sparse::print_sparse;
use serde_json::Value;

use crate::cli::DescribeArgs;

mod print_multi_vector;
mod print_rerank;
mod print_sparse;

/// What `describe` found for one id, one optional hit per catalog rather than an enum of every combination: an
/// enum would need sixteen variants for four catalogs, where independent `Option`s grow by exactly one field per
/// catalog. `BAAI/bge-m3` is the concrete id that exercises three fields at once — one set of encoder weights,
/// three independently statused catalog entries; no rerank entry shares an id with another catalog today.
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

/// Consults all four catalogs before giving up: an id only one of them carries, such as the multi-vector-only
/// `colbert-ir/colbertv2.0` or the rerank-only `cross-encoder/ms-marco-MiniLM-L6-v2`, would otherwise read as
/// unregistered.
fn resolve(id: &str) -> Option<Resolved> {
  let resolved = Resolved {
    dense: registry::lookup(id),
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

/// `list-models` prints every registered id from all four catalogs by default, which is what makes this remedy
/// true for a miss in any of them.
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
  print_text(&resolved);
  Ok(())
}

/// The JSON shape for `Resolved`. `just golden`'s recipe pipes this straight into `scripts/gen_reference.py`,
/// which reads `desc["id"]`, `desc["default_max_length"]`, `desc["pooling"]` and `desc["normalize"]` at the top
/// level for a dense regen — the only consumer of this output today (`just golden-remote` the same way;
/// `gen_reference.py --sparse`/`--multi-vector` each take a hand-authored descriptor instead, never this
/// command's own sparse or multi-vector shape). So a consumer that asked about a dense model must keep getting
/// exactly what it always got: the first present of dense, sparse, multi-vector and rerank, in that fixed
/// order, is the descriptor whose own fields sit at the top level, and every other present catalog hangs off
/// its own extra key (`"sparse"`, `"multi_vector"`, `"rerank"`) beside it — no name collides with a field any
/// descriptor type carries. Regenerating `BAAI/bge-m3`'s dense fixture (`just golden BAAI/bge-m3`) reads
/// exactly the same keys at the same top level whether or not another catalog's entry for that id exists.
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

/// A header line before a section only once more than one catalog has a hit: an id nobody has ever registered
/// twice prints exactly as it always did, with no line naming which catalog its own fields came from, the same
/// behaviour every single-catalog id had before a second catalog could ever carry the same id.
fn print_text(resolved: &Resolved) {
  let hits = [
    resolved.dense.is_some(),
    resolved.sparse.is_some(),
    resolved.multi_vector.is_some(),
    resolved.rerank.is_some(),
  ]
  .into_iter()
  .filter(|hit| *hit)
  .count();
  let label = hits > 1;
  if let Some(d) = &resolved.dense {
    if label {
      println!("dense:");
    }
    print_dense(d);
  }
  if let Some(s) = &resolved.sparse {
    if label {
      println!("sparse:");
    }
    print_sparse(s);
  }
  if let Some(mv) = &resolved.multi_vector {
    if label {
      println!("multi-vector:");
    }
    print_multi_vector(mv);
  }
  if let Some(r) = &resolved.rerank {
    if label {
      println!("rerank:");
    }
    print_rerank(r);
  }
}

fn print_dense(descriptor: &ModelDescriptor) {
  println!("id: {}", descriptor.id);
  println!("family: {:?}", descriptor.family);
  println!("dim: {}", descriptor.dim);
  println!("pooling: {:?}", descriptor.pooling);
  println!("normalize: {}", descriptor.normalize);
  println!(
    "layer norm after pooling: {}",
    descriptor.layer_norm_after_pooling
  );
  println!("max length: {}", descriptor.default_max_length);
  println!(
    "query template: {}",
    descriptor.query_template.as_deref().unwrap_or("-")
  );
  println!(
    "passage template: {}",
    descriptor.passage_template.as_deref().unwrap_or("-")
  );
  println!("license: {}", descriptor.license);
  println!("size: {:.2} GB", descriptor.size_gb);
  println!("phase: {}", descriptor.phase);
  println!(
    "backends: cpu={:?} metal={:?} cuda={:?}",
    descriptor.backends.cpu, descriptor.backends.metal, descriptor.backends.cuda
  );
  println!("default dtype: {}", descriptor.default_dtype.as_str());
  println!("dtypes:");
  print_dtype_backends(&descriptor.dtype_backends);
}

/// One line per numeric format, each broken down by device, for every catalog's section: a caller reading
/// `describe` sees `jinaai/jina-embeddings-v2-base-de`'s own f16 (or sparse `BAAI/bge-m3`'s) as
/// `cpu=Unsupported metal=Verified cuda=Untested` directly rather than one device-blind `Verified`, which said
/// nothing about the CPU refusal the builder actually enforces.
fn print_dtype_backends(dtype_backends: &candding::DtypeBackendSupport) {
  for (name, row) in [
    ("f32", dtype_backends.f32),
    ("f16", dtype_backends.f16),
    ("bf16", dtype_backends.bf16),
  ] {
    println!(
      "  {name}: cpu={:?} metal={:?} cuda={:?}",
      row.cpu, row.metal, row.cuda
    );
  }
}

#[cfg(test)]
mod tests;
