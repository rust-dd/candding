use anyhow::Context;
use anyhow::Result;
use candding::ModelDescriptor;
use candding::registry;
use candding::registry::multi_vector;
use candding::registry::sparse;
use print_multi_vector::print_multi_vector;
use print_sparse::print_sparse;
use serde_json::Value;

use crate::cli::DescribeArgs;

mod print_multi_vector;
mod print_sparse;

/// What `describe` found for one id, one optional hit per catalog rather than an enum of every combination: an
/// enum would need eight variants (empty, three singles, three pairs, one triple) and double again with a
/// fourth catalog, where three independent `Option`s grow by exactly one field each time. `BAAI/bge-m3` is the
/// concrete id that exercises every field at once — one set of encoder weights, three independently statused
/// catalog entries, all three `Some` here.
struct Resolved {
  dense: Option<ModelDescriptor>,
  sparse: Option<sparse::SparseDescriptor>,
  multi_vector: Option<multi_vector::MultiVectorDescriptor>,
}

impl Resolved {
  fn is_empty(&self) -> bool {
    self.dense.is_none() && self.sparse.is_none() && self.multi_vector.is_none()
  }
}

/// Consults all three catalogs before giving up, unlike the dense-only lookup this replaced when sparse first
/// shipped: a multi-vector-only id such as `colbert-ir/colbertv2.0` used to read as unregistered even though
/// `registry::multi_vector` already carried it, the same gap a sparse-only id used to hit before this command
/// learned to check `registry::sparse` too.
fn resolve(id: &str) -> Option<Resolved> {
  let resolved = Resolved {
    dense: registry::lookup(id),
    sparse: sparse::lookup(id),
    multi_vector: multi_vector::lookup(id),
  };
  if resolved.is_empty() {
    None
  } else {
    Some(resolved)
  }
}

/// `list-models` now prints every registered id from all three catalogs by default, which is what makes this
/// remedy true; the message it replaces named only the dense and sparse registries, so it would still have
/// undersold what the remedy could show for a multi-vector-only id even though `list-models` could already
/// print one.
fn not_registered(id: &str) -> String {
  format!(
    "`{id}` is not in the dense, sparse or multi-vector registry; run `candding list-models` to see every registered model"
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
/// exactly what it always got: whichever of dense, sparse or multi-vector is present is picked, in that fixed
/// order, as the descriptor whose own fields sit at the top level, and every other present catalog hangs off
/// its own extra key (`"sparse"`, `"multi_vector"`) beside it — neither name collides with a field either
/// descriptor type carries. Regenerating `BAAI/bge-m3`'s dense fixture (`just golden BAAI/bge-m3`) reads
/// exactly the same keys at the same top level whether or not a sparse or multi-vector entry for that id exists
/// at all.
fn describe_json(resolved: &Resolved) -> Result<Value> {
  let mut extras = Vec::new();
  let base = if let Some(d) = &resolved.dense {
    if let Some(s) = &resolved.sparse {
      extras.push(("sparse", serde_json::to_value(s)?));
    }
    if let Some(mv) = &resolved.multi_vector {
      extras.push(("multi_vector", serde_json::to_value(mv)?));
    }
    serde_json::to_value(d)?
  } else if let Some(s) = &resolved.sparse {
    if let Some(mv) = &resolved.multi_vector {
      extras.push(("multi_vector", serde_json::to_value(mv)?));
    }
    serde_json::to_value(s)?
  } else {
    let mv = resolved
      .multi_vector
      .as_ref()
      .expect("resolve() only returns Some when at least one lookup hit");
    serde_json::to_value(mv)?
  };
  let Value::Object(mut map) = base else {
    unreachable!(
      "every descriptor derives Serialize as a struct, which always serializes to an object"
    )
  };
  for (key, value) in extras {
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

/// One line per numeric format, each broken down by device: the axis this milestone added to the dense catalog,
/// so a caller reading `describe` sees `jinaai/jina-embeddings-v2-base-de`'s own f16 as `cpu=Unsupported
/// metal=Verified cuda=Untested` directly rather than the single, device-blind `Verified` the flat shape printed
/// before it, which said nothing about the CPU refusal the builder actually enforces.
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
