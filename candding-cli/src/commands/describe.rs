use anyhow::Context;
use anyhow::Result;
use candding::ModelDescriptor;
use candding::SparseComputation;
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

/// The JSON shape for each of the three `Resolved` cases. `just golden`'s recipe pipes this straight into
/// `scripts/gen_reference.py`, which reads `desc["id"]`, `desc["default_max_length"]`, `desc["pooling"]` and
/// `desc["normalize"]` at the top level for a dense regen — the only consumer of this output today (`just
/// golden-remote` the same way; `gen_reference.py --sparse` takes a hand-authored descriptor instead, never this
/// command's own sparse shape). So a consumer that asked about a dense model must get exactly what it always
/// got: for `Both`, the dense descriptor's own fields stay at the top level, unmoved by a sparse entry existing
/// for the same id, and the sparse side hangs off one extra `"sparse"` key — `ModelDescriptor` has no field of
/// that name, so it cannot collide. Regenerating `BAAI/bge-m3`'s dense fixture (`just golden BAAI/bge-m3`) reads
/// exactly the same keys at the same top level whether or not a sparse entry for that id exists at all.
fn describe_json(resolved: &Resolved) -> Result<Value> {
  Ok(match resolved {
    Resolved::Dense(d) => serde_json::to_value(d)?,
    Resolved::Sparse(s) => serde_json::to_value(s)?,
    Resolved::Both(d, s) => {
      let Value::Object(mut map) = serde_json::to_value(d)? else {
        unreachable!(
          "ModelDescriptor derives Serialize as a struct, which always serializes to an object"
        )
      };
      map.insert("sparse".into(), serde_json::to_value(s)?);
      Value::Object(map)
    }
  })
}

fn print_json(resolved: &Resolved) -> Result<()> {
  println!(
    "{}",
    serde_json::to_string_pretty(&describe_json(resolved)?)?
  );
  Ok(())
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

  /// A dense-only id's JSON is the dense descriptor's own fields at the top level, nothing nested under
  /// `"sparse"` or `"dense"` — the shape `gen_reference.py`'s dense path has always read.
  #[test]
  fn json_shape_dense_only_is_flat_with_no_sparse_key() {
    let resolved = resolve("sentence-transformers/all-mpnet-base-v2").unwrap();
    let value = describe_json(&resolved).unwrap();
    assert_eq!(value["id"], "sentence-transformers/all-mpnet-base-v2");
    assert!(value.get("pooling").is_some());
    assert!(value.get("default_max_length").is_some());
    assert!(value.get("sparse").is_none());
    assert!(value.get("dense").is_none());
  }

  /// A sparse-only id's JSON is the sparse descriptor's own fields at the top level: still an `id` and a
  /// `default_max_length` for `gen_reference.py --sparse`'s hand-authored-descriptor caller to eventually read,
  /// but a `head` and `vocab_size` in place of the dense fields that make no sense for a head with no separate
  /// pooling stage.
  #[test]
  fn json_shape_sparse_only_is_flat_with_no_dense_fields() {
    let resolved = resolve("prithivida/Splade_PP_en_v1").unwrap();
    let value = describe_json(&resolved).unwrap();
    assert_eq!(value["id"], "prithivida/Splade_PP_en_v1");
    assert!(value.get("head").is_some());
    assert!(value.get("vocab_size").is_some());
    assert!(value.get("pooling").is_none());
    assert!(value.get("dense").is_none());
  }

  /// `Qdrant/bm25`'s JSON tells the truth about a `Computed` entry rather than printing a value that reads as
  /// verified: `family` is JSON `null`, not a guessed architecture; `weights` is the literal string
  /// `"no_weights"`, not one of the three real file formats; `computation` itself is present and says
  /// `"computed"`, the one key every consumer can branch on directly rather than re-deriving this shape from
  /// `weights` alone.
  #[test]
  fn json_shape_for_a_computed_entry_names_no_family_and_no_real_weights_format() {
    let resolved = resolve("Qdrant/bm25").unwrap();
    let value = describe_json(&resolved).unwrap();
    assert_eq!(value["id"], "Qdrant/bm25");
    assert_eq!(value["family"], serde_json::Value::Null);
    assert_eq!(value["weights"], "no_weights");
    assert_eq!(value["computation"], "computed");
    assert_eq!(value["vocab_size"], 0);
  }

  /// `BAAI/bge-m3`'s JSON keeps the dense descriptor at the top level — the exact contract `just golden
  /// BAAI/bge-m3` depends on, since `gen_reference.py`'s dense path reads `desc["id"]`, `desc["pooling"]` and
  /// `desc["normalize"]` there — and adds the sparse descriptor under one extra `"sparse"` key rather than
  /// wrapping both sides under `"dense"`/`"sparse"`, which would have broken that same consumer.
  #[test]
  fn json_shape_both_keeps_dense_at_top_level_and_nests_sparse() {
    let resolved = resolve("BAAI/bge-m3").unwrap();
    let value = describe_json(&resolved).unwrap();
    assert_eq!(value["id"], "BAAI/bge-m3");
    assert!(value.get("pooling").is_some());
    assert!(value.get("normalize").is_some());
    assert!(value.get("default_max_length").is_some());
    let sparse = value
      .get("sparse")
      .expect("sparse key present for a dual-registered id");
    assert_eq!(sparse["id"], "BAAI/bge-m3");
    assert!(sparse.get("head").is_some());
    assert!(sparse.get("vocab_size").is_some());
    assert!(sparse.get("pooling").is_none());
  }
}
