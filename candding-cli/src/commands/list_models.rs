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
    let head = format!("{:?}", model.head).to_ascii_lowercase();
    let dtypes = format!(
      "f32:{} f16:{} bf16:{}",
      status(model.dtypes.f32),
      status(model.dtypes.f16),
      status(model.dtypes.bf16)
    );
    println!(
      "{:<62} {:<10} {:>8} {:>7} {:>5} {:<40} {}",
      model.id,
      head,
      model.vocab_size,
      model.default_max_length,
      model.phase,
      dtypes,
      model.license
    );
  }
}

fn status(support: candding::Support) -> String {
  format!("{support:?}").to_ascii_lowercase()
}
