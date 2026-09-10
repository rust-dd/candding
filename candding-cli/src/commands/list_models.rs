use anyhow::Result;
use candding::registry;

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
  Ok(())
}

fn status(support: candding::Support) -> String {
  format!("{support:?}").to_ascii_lowercase()
}
