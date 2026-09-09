use std::ffi::OsStr;

use anyhow::Result;
use anyhow::bail;
use candding::hub::cli::download_command;
use candding::registry;

use crate::cli::FetchArgs;

pub fn run(args: FetchArgs) -> Result<()> {
  let ids: Vec<String> = match args.target.strip_prefix("phase:") {
    Some(phase) => registry::by_phase(phase.parse()?)
      .into_iter()
      .map(|d| d.id)
      .collect(),
    None => vec![args.target.clone()],
  };
  if ids.is_empty() {
    bail!("no models match {}", args.target);
  }
  for id in ids {
    println!("fetching {id}");
    let status =
      download_command(OsStr::new("hf"), &id, args.revision.as_deref(), false).status()?;
    if !status.success() {
      bail!("hf download {id} failed with {status}");
    }
  }
  Ok(())
}
