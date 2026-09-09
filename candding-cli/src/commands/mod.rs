//! Subcommand implementations.

mod describe;
mod fetch;
mod list_models;

use anyhow::Result;

use crate::cli::Cli;
use crate::cli::Command;

pub fn run(cli: Cli) -> Result<()> {
  match cli.command {
    Command::Describe(args) => describe::run(args),
    Command::Fetch(args) => fetch::run(args),
    Command::ListModels(args) => list_models::run(args),
  }
}
