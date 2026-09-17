use anyhow::Context;
use anyhow::Result;
use candding::ModelDescriptor;
use candding::WeightsFormat;
use candding::registry;
use candding::registry::sparse;
use serde_json::Value;

use crate::cli::DescribeArgs;

/// What `describe` found for one id. The two catalogs are looked up independently, so an id can turn up in
/// either alone or in both at once — `BAAI/bge-m3`'s own shape, one set of encoder weights carrying a dense
/// descriptor and a sparse one side by side — which is why this has three cases rather than collapsing to
/// `Option<Either<..>>`.
enum Resolved {
  Dense(ModelDescriptor),
  Sparse(sparse::SparseDescriptor),
  Both(ModelDescriptor, sparse::SparseDescriptor),
}

/// Consults both catalogs before giving up, unlike the dense-only lookup this replaces: a sparse-only id such
/// as `prithivida/Splade_PP_en_v1` used to read as unregistered even though `registry::sparse` already carried
/// it.
fn resolve(id: &str) -> Option<Resolved> {
  match (registry::lookup(id), sparse::lookup(id)) {
    (Some(dense), Some(sparse_hit)) => Some(Resolved::Both(dense, sparse_hit)),
    (Some(dense), None) => Some(Resolved::Dense(dense)),
    (None, Some(sparse_hit)) => Some(Resolved::Sparse(sparse_hit)),
    (None, None) => None,
  }
}

/// `list-models` now prints every registered id from both catalogs by default, which is what makes this remedy
/// true; the message it replaces recommended the same command back when that command could not see the sparse
/// half either.
fn not_registered(id: &str) -> String {
  format!(
    "`{id}` is not in the dense or sparse registry; run `candding list-models` to see every registered model"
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

fn print_json(resolved: &Resolved) -> Result<()> {
  let value = match resolved {
    Resolved::Dense(d) => {
      println!("{}", serde_json::to_string_pretty(d)?);
      return Ok(());
    }
    Resolved::Sparse(s) => sparse_json(s)?,
    Resolved::Both(d, s) => {
      let mut map = serde_json::Map::new();
      map.insert("dense".into(), serde_json::to_value(d)?);
      map.insert("sparse".into(), sparse_json(s)?);
      Value::Object(map)
    }
  };
  println!("{}", serde_json::to_string_pretty(&value)?);
  Ok(())
}

/// `SparseDescriptor` carries no `Serialize` impl of its own, so this builds its JSON by hand from fields that
/// are themselves serializable, rather than deriving one more thing on a type this task does not own.
fn sparse_json(d: &sparse::SparseDescriptor) -> Result<Value> {
  let weights = match d.weights {
    WeightsFormat::Safetensors => "safetensors",
    WeightsFormat::Pickle => "pickle",
  };
  let mut map = serde_json::Map::new();
  map.insert("id".into(), serde_json::to_value(&d.id)?);
  map.insert("family".into(), serde_json::to_value(d.family)?);
  map.insert("head".into(), serde_json::to_value(d.head)?);
  map.insert("vocab_size".into(), serde_json::to_value(d.vocab_size)?);
  map.insert(
    "default_max_length".into(),
    serde_json::to_value(d.default_max_length)?,
  );
  map.insert("backends".into(), serde_json::to_value(d.backends)?);
  map.insert("dtypes".into(), serde_json::to_value(d.dtypes)?);
  map.insert("license".into(), serde_json::to_value(&d.license)?);
  map.insert("size_gb".into(), serde_json::to_value(d.size_gb)?);
  map.insert("phase".into(), serde_json::to_value(d.phase)?);
  map.insert("weights".into(), serde_json::to_value(weights)?);
  map.insert("gated".into(), serde_json::to_value(d.gated)?);
  Ok(Value::Object(map))
}

fn print_text(resolved: &Resolved) {
  match resolved {
    Resolved::Dense(d) => print_dense(d),
    Resolved::Sparse(s) => print_sparse(s),
    Resolved::Both(d, s) => {
      println!("dense:");
      print_dense(d);
      println!("sparse:");
      print_sparse(s);
    }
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
fn print_sparse(descriptor: &sparse::SparseDescriptor) {
  println!("id: {}", descriptor.id);
  println!("family: {:?}", descriptor.family);
  println!("head: {:?}", descriptor.head);
  println!("vocabulary: {}", descriptor.vocab_size);
  println!("max length: {}", descriptor.default_max_length);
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
mod tests {
  use super::*;

  /// `prithivida/Splade_PP_en_v1` is registered only in the sparse catalog; `resolve` must find it there
  /// rather than reporting no hit just because the dense lookup alone would miss it — the exact bug this
  /// milestone fixes.
  #[test]
  fn resolve_finds_a_sparse_only_id() {
    assert!(matches!(
      resolve("prithivida/Splade_PP_en_v1"),
      Some(Resolved::Sparse(_))
    ));
  }

  /// A model no sparse head has been built for resolves as dense alone — the case `describe` already handled
  /// correctly, pinned here against a regression from the new branch.
  #[test]
  fn resolve_finds_a_dense_only_id() {
    assert!(matches!(
      resolve("sentence-transformers/all-mpnet-base-v2"),
      Some(Resolved::Dense(_))
    ));
  }

  /// `BAAI/bge-m3` is one set of encoder weights behind two independently statused catalog entries; the spec
  /// calls this the normal case, not an error, so it must resolve as `Both` rather than either alone.
  #[test]
  fn resolve_finds_an_id_registered_in_both_catalogs() {
    assert!(matches!(resolve("BAAI/bge-m3"), Some(Resolved::Both(_, _))));
  }

  /// The message this replaces named only the dense registry and recommended a command that could not have
  /// shown a sparse-only id either; this one names both catalogs and its remedy is now accurate.
  #[test]
  fn unknown_id_error_names_both_registries_and_a_working_remedy() {
    assert!(resolve("nope/nothing").is_none());
    let message = not_registered("nope/nothing");
    assert!(message.contains("dense"), "{message}");
    assert!(message.contains("sparse"), "{message}");
    assert!(message.contains("candding list-models"), "{message}");
  }
}
