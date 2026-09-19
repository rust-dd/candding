use anyhow::Result;
use candding::registry;
use candding::registry::sparse;

use crate::cli::ListModelsArgs;

pub fn run(args: ListModelsArgs) -> Result<()> {
  let models = match args.phase {
    Some(phase) => registry::by_phase(phase),
    None => registry::all(),
  };
  let sparse_models = match args.phase {
    Some(phase) => sparse::by_phase(phase),
    None => sparse::all(),
  };
  if args.json {
    return print_json(&models, &sparse_models);
  }
  println!(
    "{:<62} {:>5} {:<10} {:>7} {:>5} {:<8} {:<40} license",
    "model", "dim", "pooling", "max_len", "phase", "default", "dtypes"
  );
  for model in models {
    let pooling = format!("{:?}", model.pooling).to_ascii_lowercase();
    let dtypes = format!(
      "f32:{} f16:{} bf16:{}",
      status(model.dtypes.f32),
      status(model.dtypes.f16),
      status(model.dtypes.bf16)
    );
    println!(
      "{:<62} {:>5} {:<10} {:>7} {:>5} {:<8} {:<40} {}",
      model.id,
      model.dim,
      pooling,
      model.default_max_length,
      model.phase,
      model.default_dtype.as_str(),
      dtypes,
      model.license
    );
  }

  print_sparse_table(sparse_models);
  Ok(())
}

/// `--json`'s own shape now that a sparse model has shipped: two sibling arrays, `dense` and `sparse`, rather
/// than the one bare array this command printed before any sparse entry existed. Kept as two arrays rather than
/// merged into one, for the same reason the text output prints two tables: a sparse row has no `dim`, `pooling`
/// or `normalize`, so folding it into the dense array would mean every consumer either tolerates absent fields
/// on some rows or re-derives which catalog a row came from — `computation` alone cannot do that, since it exists
/// only on a sparse row. `models-json.ts` is this command's own only JSON consumer today, and reads `dense` and
/// `sparse` directly rather than the bare array it used to parse; `scripts/gen_reference.py` never runs this
/// command at all; it reads a `describe --json` descriptor from a file, so its own top-level fields are
/// untouched by this shape changing under a command it never calls.
fn json_value(
  models: &[registry::ModelDescriptor],
  sparse_models: &[sparse::SparseDescriptor],
) -> Result<serde_json::Value> {
  let mut fields = serde_json::Map::new();
  fields.insert("dense".to_string(), serde_json::to_value(models)?);
  fields.insert("sparse".to_string(), serde_json::to_value(sparse_models)?);
  Ok(serde_json::Value::Object(fields))
}

fn print_json(
  models: &[registry::ModelDescriptor],
  sparse_models: &[sparse::SparseDescriptor],
) -> Result<()> {
  println!(
    "{}",
    serde_json::to_string_pretty(&json_value(models, sparse_models)?)?
  );
  Ok(())
}

/// A sparse row has no `dim`, `pooling` or `normalize`, so it cannot be a row in the dense table above; this
/// prints as a second table with its own header, and only when the filter actually selects a sparse entry, so
/// a dense-only phase prints nothing new below its own table.
///
/// `vocab` and `max_len` print `n/a` for a `Computed` entry (`Qdrant/bm25` today) rather than its literal stored
/// values: `vocab_size` is `0`, which reads as a real, and wrong, vocabulary size rather than "there is no
/// vocabulary," and `default_max_length` is `usize::MAX`, which would blow out this column's own width and read
/// as a bug rather than "the reference does not truncate." `dtypes` keeps the same `f32:.. f16:.. bf16:..` shape
/// for every row, `Computed` included: `status`'s own lowercased `Support::NotApplicable` renders as `n/a` there
/// too, so a `Computed` row's three dtype cells read the same as its `n/a` vocabulary and length rather than a
/// fourth, differently-spelled way of saying the same thing.
fn print_sparse_table(models: Vec<sparse::SparseDescriptor>) {
  if models.is_empty() {
    return;
  }
  println!();
  println!(
    "{:<62} {:<10} {:>8} {:>7} {:>5} {:<40} license",
    "model", "head", "vocab", "max_len", "phase", "dtypes"
  );
  for model in models {
    let computed = model.computation == candding::SparseComputation::Computed;
    let head = format!("{:?}", model.head).to_ascii_lowercase();
    let vocab = if computed {
      "n/a".to_string()
    } else {
      model.vocab_size.to_string()
    };
    let max_len = if computed {
      "n/a".to_string()
    } else {
      model.default_max_length.to_string()
    };
    let dtypes = format!(
      "f32:{} f16:{} bf16:{}",
      status(model.dtypes.f32),
      status(model.dtypes.f16),
      status(model.dtypes.bf16)
    );
    println!(
      "{:<62} {:<10} {:>8} {:>7} {:>5} {:<40} {}",
      model.id, head, vocab, max_len, model.phase, dtypes, model.license
    );
  }
}

/// `NotApplicable` renders as `n/a`, matching `print_sparse_table`'s own `vocab`/`max_len` cells for the same
/// row, rather than the derived-`Debug` `notapplicable` every other variant's lowercased name would otherwise
/// read as here — one unbroken word that reads as a typo next to `verified`/`untested`/`unsupported`.
fn status(support: candding::Support) -> String {
  if support == candding::Support::NotApplicable {
    return "n/a".to_string();
  }
  format!("{support:?}").to_ascii_lowercase()
}

#[cfg(test)]
mod tests {
  use candding::Support;
  use candding::registry;
  use candding::registry::sparse;

  use super::json_value;
  use super::status;

  #[test]
  fn not_applicable_renders_as_n_slash_a_not_a_run_together_word() {
    assert_eq!(status(Support::NotApplicable), "n/a");
  }

  #[test]
  fn every_other_status_still_lowercases_its_debug_name() {
    assert_eq!(status(Support::Verified), "verified");
    assert_eq!(status(Support::Untested), "untested");
    assert_eq!(status(Support::Unsupported), "unsupported");
    assert_eq!(status(Support::Pending), "pending");
  }

  /// `Qdrant/bm25` is a real registered entry by the time this runs; if `list-models`'s own filter ever stopped
  /// finding it, this fails here rather than only by a human noticing a missing row in the printed table.
  #[test]
  fn bm25_is_reachable_through_the_sparse_registry_for_phase_three() {
    assert!(
      candding::registry::sparse::by_phase(3)
        .iter()
        .any(|d| d.id == "Qdrant/bm25")
    );
  }

  /// The two catalogs stay two arrays in `--json` too, matching the two tables the text output prints: a
  /// merged array would need every consumer to tolerate absent `dim`/`pooling` on some rows rather than
  /// reading a `dense` array where those fields are always present.
  #[test]
  fn json_value_keeps_dense_and_sparse_as_two_separate_top_level_arrays() {
    let value = json_value(&registry::all(), &sparse::all()).unwrap();
    assert_eq!(
      value["dense"].as_array().unwrap().len(),
      registry::all().len()
    );
    assert_eq!(
      value["sparse"].as_array().unwrap().len(),
      sparse::all().len()
    );
  }

  /// Registering a sparse-only id must never grow the dense array: the dense catalog's own count is the one
  /// this repository states as 35 models across nine families in the README, the docs and three registry
  /// tests, and nothing about listing sparse models alongside it may make that number ambiguous.
  #[test]
  fn json_value_dense_array_never_carries_a_sparse_only_id() {
    let value = json_value(&registry::all(), &sparse::all()).unwrap();
    let dense_ids: Vec<&str> = value["dense"]
      .as_array()
      .unwrap()
      .iter()
      .map(|d| d["id"].as_str().unwrap())
      .collect();
    assert!(!dense_ids.contains(&"prithivida/Splade_PP_en_v1"));
    assert!(!dense_ids.contains(&"Qdrant/bm25"));
  }

  /// `Qdrant/bm25`'s JSON here must read the same as `describe --json` already renders it: `null` family, the
  /// literal `no_weights` format and `computed`, never a value that reads as a checked, verified checkpoint.
  #[test]
  fn json_value_renders_bm25_as_honestly_as_describe_does() {
    let value = json_value(&registry::all(), &sparse::all()).unwrap();
    let bm25 = value["sparse"]
      .as_array()
      .unwrap()
      .iter()
      .find(|d| d["id"] == "Qdrant/bm25")
      .expect("Qdrant/bm25 is a registered sparse entry");
    assert_eq!(bm25["family"], serde_json::Value::Null);
    assert_eq!(bm25["weights"], "no_weights");
    assert_eq!(bm25["computation"], "computed");
    assert_eq!(bm25["vocab_size"], 0);
  }

  /// `--json` filters both catalogs by the same `--phase` the text tables already use; phase 3 has no dense
  /// entries at all today, so a dense/sparse mix-up here would show up as a nonempty `dense` array instead.
  #[test]
  fn json_value_applies_the_same_phase_filter_to_both_catalogs() {
    let value = json_value(&registry::by_phase(3), &sparse::by_phase(3)).unwrap();
    assert!(value["dense"].as_array().unwrap().is_empty());
    assert_eq!(
      value["sparse"].as_array().unwrap().len(),
      sparse::by_phase(3).len()
    );
  }
}
