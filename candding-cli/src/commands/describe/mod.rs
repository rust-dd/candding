use anyhow::Context;
use anyhow::Result;
use candding::ModelDescriptor;
use candding::SparseComputation;
use candding::registry;
use candding::registry::multi_vector;
use candding::registry::sparse;
use serde_json::Value;

use crate::cli::DescribeArgs;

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
  println!(
    "dtypes: f32={:?} f16={:?} bf16={:?}",
    descriptor.dtypes.f32, descriptor.dtypes.f16, descriptor.dtypes.bf16
  );
}

/// The fields a sparse entry actually has: no `dim`, `pooling`, `normalize` or `default_dtype`, because a
/// sparse head has no separate pooling stage and no dtype the builder picks when the caller names none.
///
/// `computation` prints first among the fields that differ for `Qdrant/bm25`, and a `Computed` entry gets its
/// own rendering for `family`, `vocabulary`, `max length` and `size` rather than the same format string as every
/// `Encoded` entry: printing `descriptor.family` unconditionally would read as `None`, a value with no plainer
/// meaning than "no encoder" only to someone who already knows this crate's own schema; printing `default_max_length`
/// unconditionally would read as `18446744073709551615`, which looks like a bug rather than "no cap the reference
/// imposes." `weights`, `backends` and `dtypes` need no such rewriting: `NoWeights` and `NotApplicable` already
/// read as what they mean without a caller needing to already know this schema, so those three keep the same
/// `{:?}` every other entry uses, plus one trailing line naming why they all say the same thing here.
fn print_sparse(descriptor: &sparse::SparseDescriptor) {
  println!("id: {}", descriptor.id);
  println!("computation: {:?}", descriptor.computation);
  match descriptor.family {
    Some(family) => println!("family: {family:?}"),
    None => println!("family: none (no encoder)"),
  }
  println!("head: {:?}", descriptor.head);
  if descriptor.computation == SparseComputation::Computed {
    println!("vocabulary: none (hash-indexed, unbounded range)");
    println!("max length: unbounded (the reference does not truncate)");
  } else {
    println!("vocabulary: {}", descriptor.vocab_size);
    println!("max length: {}", descriptor.default_max_length);
  }
  println!("license: {}", descriptor.license);
  if descriptor.computation == SparseComputation::Computed {
    println!("size: under 0.01 GB (nothing fetched; compiled into the crate)");
  } else {
    println!("size: {:.2} GB", descriptor.size_gb);
  }
  println!("phase: {}", descriptor.phase);
  println!("weights: {:?}", descriptor.weights);
  println!("gated: {}", descriptor.gated);
  println!(
    "backends: cpu={:?} metal={:?} cuda={:?}",
    descriptor.backends.cpu, descriptor.backends.metal, descriptor.backends.cuda
  );
  println!(
    "dtypes: f32={:?} f16={:?} bf16={:?}",
    descriptor.dtypes.f32, descriptor.dtypes.f16, descriptor.dtypes.bf16
  );
  if descriptor.computation == SparseComputation::Computed {
    println!(
      "note: every backend and dtype above is not applicable, not merely untested — this head has no device and no numeric format anywhere in its own computation"
    );
  }
}

/// The fields a multi-vector entry actually has: no `dim`, `pooling` or `normalize` in the dense sense (its own
/// shape is a projection with an input width, an output width and a bias, not one pooled number) and no
/// `vocab_size` (nothing here indexes a shared vocabulary). `query marker`/`document marker`/`query length`
/// print `-` for `BAAI/bge-m3`, whose own head marks no such contract, rather than a blank line or a `None`
/// that reads as a bug — the same `-` convention `print_dense` already uses for an absent template.
fn print_multi_vector(descriptor: &multi_vector::MultiVectorDescriptor) {
  println!("id: {}", descriptor.id);
  println!("family: {:?}", descriptor.family);
  println!("head: {:?}", descriptor.head);
  println!("max length: {}", descriptor.default_max_length);
  println!("keeps classification row: {}", descriptor.keeps_cls_row);
  println!(
    "projection: {} -> {} (bias: {})",
    descriptor.projection_in, descriptor.projection_out, descriptor.projection_bias
  );
  println!("normalize: {}", descriptor.normalize);
  println!("score reduction: {:?}", descriptor.score_reduction);
  println!(
    "query marker: {}",
    descriptor.query_marker.as_deref().unwrap_or("-")
  );
  println!(
    "document marker: {}",
    descriptor.document_marker.as_deref().unwrap_or("-")
  );
  println!(
    "query length: {}",
    descriptor
      .query_length
      .map(|n| n.to_string())
      .unwrap_or_else(|| "-".to_string())
  );
  println!(
    "attends to its own mask tokens: {}",
    descriptor.attends_to_mask_tokens
  );
  println!("license: {}", descriptor.license);
  println!("size: {:.2} GB", descriptor.size_gb);
  println!("phase: {}", descriptor.phase);
  println!("weights: {:?}", descriptor.weights);
  println!("gated: {}", descriptor.gated);
  println!(
    "backends: cpu={:?} metal={:?} cuda={:?}",
    descriptor.backends.cpu, descriptor.backends.metal, descriptor.backends.cuda
  );
  println!(
    "dtypes: f32={:?} f16={:?} bf16={:?}",
    descriptor.dtypes.f32, descriptor.dtypes.f16, descriptor.dtypes.bf16
  );
}

#[cfg(test)]
mod tests;
