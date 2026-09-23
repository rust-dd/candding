//! Subcommand implementations.

mod bench;
mod common;
mod describe;
mod embed;
mod fetch;
mod list_models;
mod rerank;

use anyhow::Result;

use crate::cli::Cli;
use crate::cli::Command;

pub fn run(cli: Cli) -> Result<()> {
  match cli.command {
    Command::Bench(args) => bench::run(args),
    Command::Describe(args) => describe::run(args),
    Command::Embed(args) => embed::run(args),
    Command::Fetch(args) => fetch::run(args),
    Command::ListModels(args) => list_models::run(args),
    Command::Rerank(args) => rerank::run(args),
  }
}
