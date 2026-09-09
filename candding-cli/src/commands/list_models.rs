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
    "{:<62} {:>5} {:<10} {:>7} {:>5}  license",
    "model", "dim", "pooling", "max_len", "phase"
  );
  for model in models {
    let pooling = format!("{:?}", model.pooling).to_ascii_lowercase();
    println!(
      "{:<62} {:>5} {:<10} {:>7} {:>5}  {}",
      model.id, model.dim, pooling, model.default_max_length, model.phase, model.license
    );
  }
  Ok(())
}
