//! Command-line definitions.

use clap::Args;
use clap::Parser;
use clap::Subcommand;

#[derive(Parser)]
#[command(name = "candding", version, about = "Pure candle embeddings")]
pub struct Cli {
  #[command(subcommand)]
  pub command: Command,
}

#[derive(Subcommand)]
pub enum Command {
  /// Print a registry descriptor
  Describe(DescribeArgs),
  /// List registry models
  ListModels(ListModelsArgs),
  /// Download a model, or every model of a phase with `phase:<n>`, through the hf cli
  Fetch(FetchArgs),
}

#[derive(Args)]
pub struct DescribeArgs {
  pub model: String,
  #[arg(long)]
  pub json: bool,
}

#[derive(Args)]
pub struct ListModelsArgs {
  #[arg(long)]
  pub phase: Option<u8>,
  #[arg(long)]
  pub json: bool,
}

#[derive(Args)]
pub struct FetchArgs {
  pub target: String,
  #[arg(long)]
  pub revision: Option<String>,
}
