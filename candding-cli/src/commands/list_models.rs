use anyhow::Result;
use candding::registry;
use candding::registry::sparse;

use crate::cli::ListModelsArgs;

pub fn run(args: ListModelsArgs) -> Result<()> {
  let models = match args.phase {
    Some(phase) => registry::by_phase(phase),
    None => registry::all(),
  };
  if args.json {
    println!("{}", serde_json::to_string_pretty(&models)?);
    return Ok(());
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

  let sparse_models = match args.phase {
    Some(phase) => sparse::by_phase(phase),
    None => sparse::all(),
  };
  print_sparse_table(sparse_models);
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
}
