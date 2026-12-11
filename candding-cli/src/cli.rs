use clap::Args;
use clap::Parser;
use clap::Subcommand;
use clap::ValueEnum;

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
  /// Download a model, or every model of a phase with `phase:<n>`, into the Hugging Face cache
  Fetch(FetchArgs),
  /// Embed texts or images and print vectors
  Embed(EmbedArgs),
  /// Score documents against a query with a reranker and print them best first
  Rerank(RerankArgs),
  /// Measure documents per second at several batch sizes
  Bench(BenchArgs),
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

#[derive(Clone, Copy, ValueEnum)]
pub enum DeviceArg {
  Auto,
  Cpu,
  Metal,
  Cuda,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum DtypeArg {
  F32,
  F16,
  Bf16,
}

#[derive(Args)]
pub struct EmbedArgs {
  pub model: String,
  pub texts: Vec<String>,
  /// Apply the query adapter or template
  #[arg(long, conflicts_with = "passage")]
  pub query: bool,
  /// Apply the passage adapter or template
  #[arg(long)]
  pub passage: bool,
  /// Apply a dense model's named task adapter and input prefix
  #[arg(long, conflicts_with_all = ["query", "passage", "image", "sparse", "multi_vector"])]
  pub task: Option<String>,
  /// Matryoshka dimension
  #[arg(long)]
  pub dim: Option<usize>,
  /// Embed with the model's sparse head instead of its dense one
  #[arg(long, conflicts_with_all = ["dim", "query", "passage"])]
  pub sparse: bool,
  /// Embed with the model's multi-vector head instead of its dense one
  #[arg(long, conflicts_with_all = ["dim", "sparse", "passage"])]
  pub multi_vector: bool,
  /// Embed PNG or JPEG files. Combine with --multi-vector for document page retrieval.
  #[arg(long, conflicts_with_all = ["sparse", "query", "passage", "count", "dim", "max_length"])]
  pub image: bool,
  /// Print token counts instead of vectors
  #[arg(long)]
  pub count: bool,
  #[arg(long, value_enum, default_value_t = DeviceArg::Auto)]
  pub device: DeviceArg,
  /// Weight dtype; the model's default dtype when omitted
  #[arg(long, value_enum)]
  pub dtype: Option<DtypeArg>,
  #[arg(long)]
  pub max_length: Option<usize>,
  /// Return the pooled vector, or each multi-vector row, without L2 normalization
  #[arg(long)]
  pub no_normalize: bool,
  #[arg(long)]
  pub json: bool,
}

#[derive(Args)]
pub struct RerankArgs {
  pub model: String,
  pub query: String,
  #[arg(required = true)]
  pub documents: Vec<String>,
  #[arg(long)]
  pub json: bool,
  /// Print each pair's token count in input order instead of scoring, the total over the document's windows for a
  /// windowed reranker
  #[arg(long, conflicts_with = "json")]
  pub count: bool,
  /// Instruction a prompt reranker renders instead of its default one; a pair or a windowed reranker refuses it
  #[arg(long)]
  pub instruction: Option<String>,
  #[arg(long, value_enum, default_value_t = DeviceArg::Auto)]
  pub device: DeviceArg,
  /// Weight dtype; the model's default dtype when omitted
  #[arg(long, value_enum)]
  pub dtype: Option<DtypeArg>,
  #[arg(long)]
  pub max_length: Option<usize>,
  #[arg(long)]
  pub batch_size: Option<usize>,
}

#[derive(Args)]
pub struct BenchArgs {
  pub model: String,
  #[arg(long, value_enum, default_value_t = DeviceArg::Auto)]
  pub device: DeviceArg,
  /// Weight dtype; the model's default dtype when omitted
  #[arg(long, value_enum)]
  pub dtype: Option<DtypeArg>,
  /// Number of synthetic documents
  #[arg(long, default_value_t = 256)]
  pub docs: usize,
  #[arg(long, value_delimiter = ',', default_value = "1,8,32")]
  pub batch_sizes: Vec<usize>,
}
