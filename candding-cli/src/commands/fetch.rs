use std::ffi::OsStr;
use std::io::ErrorKind;

use anyhow::Result;
use anyhow::bail;
use candding::hub::cli::download_command;
use candding::hub::download_hint;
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
    let revision = args.revision.as_deref();
    let status = match download_command(OsStr::new("hf"), &id, revision, false).status() {
      Ok(status) => status,
      Err(e) if e.kind() == ErrorKind::NotFound => {
        let hint = download_hint(&id, revision.unwrap_or("main"));
        bail!(
          "the `hf` cli is not installed; install it with `pip install huggingface_hub` or `uv tool install huggingface_hub`, then run `{hint}`"
        );
      }
      Err(e) => return Err(e.into()),
    };
    if !status.success() {
      bail!("hf download {id} failed with {status}");
    }
  }
  Ok(())
}
