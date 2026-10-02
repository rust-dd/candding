//! Error type shared by the whole crate.

use std::path::PathBuf;

use thiserror::Error;

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum CanddingError {
  #[error("model `{id}` not found in the hugging face cache; run `{hint}`")]
  ModelNotFound { id: String, hint: String },
  #[error(
    "the `hf` cli is not installed; install it with `pip install huggingface_hub` or `uv tool install huggingface_hub`, then run `{hint}`"
  )]
  HfCliMissing { hint: String },
  #[error("`hf download` failed with status {status}: {stderr}")]
  HfCliFailed { status: i32, stderr: String },
  #[error("model `{id}` is gated; accept its license on huggingface.co and run `hf auth login`")]
  GatedModel { id: String },
  #[error("unsupported architecture `{0}`")]
  UnsupportedArchitecture(String),
  /// Unlike the dense builder, the sparse one has no sentence-transformers-style snapshot convention to fall
  /// back on: nothing on disk says whether a checkpoint runs `SparseHead::SpladeMlm` or `SparseHead::M3Linear`,
  /// so an id outside the sparse registry is refused here rather than guessed.
  #[error(
    "model `{0}` is not in the sparse registry, and no descriptor was supplied: an unregistered sparse model has no snapshot convention to infer its head or vocabulary from"
  )]
  UnregisteredSparseModel(String),
  /// The multi-vector counterpart of `UnregisteredSparseModel`: nothing on disk says whether a checkpoint runs
  /// `MultiVectorHead::M3Colbert` or `StanfordColbert`, or what its projection's own shape is, so an id outside
  /// the multi-vector registry is refused here rather than guessed.
  #[error(
    "model `{0}` is not in the multi-vector registry, and no descriptor was supplied: an unregistered multi-vector model has no snapshot convention to infer its head or projection shape from"
  )]
  UnregisteredMultiVectorModel(String),
  /// The rerank counterpart of `UnregisteredMultiVectorModel`: nothing on disk says whether a checkpoint runs
  /// `RerankHead::BertPooler` or `RobertaClassificationHead`, or which `ScoreActivation` its own reference
  /// produces, so an id outside the rerank registry is refused here rather than guessed — guessing this
  /// particular pair of facts wrong is exactly the trap this milestone's own brief names by name.
  #[error(
    "model `{0}` is not in the rerank registry, and no descriptor was supplied: an unregistered rerank model has no snapshot convention to infer its head or score activation from"
  )]
  UnregisteredRerankModel(String),
  /// `TextEmbeddingBuilder` reached with a hub id the dense catalog does not carry and another catalog does, with
  /// or without a descriptor: loading it as an unregistered snapshot, or under a supplied dense descriptor, would
  /// run that checkpoint's encoder through the dense pipeline and return a vector with no error, as a reranker's
  /// encoder mean-pooled.
  #[error(
    "model `{model}` is registered in the {catalog} catalog, not the dense one: load it with {entry_point}"
  )]
  NonDenseModel {
    model: String,
    catalog: String,
    entry_point: String,
  },
  #[error(
    "model `{model}` cannot run in {dtype}: the catalog marks that dtype unsupported for this model"
  )]
  UnsupportedDtype { model: String, dtype: String },
  #[error("model `{model}` cannot run on {device}: {op} is not supported")]
  UnsupportedOnDevice {
    model: String,
    device: String,
    op: String,
  },
  #[error("model `{0}` does not support matryoshka truncation")]
  MrlUnsupported(String),
  #[error("invalid matryoshka dimension {requested}: model dimension is {dim}")]
  InvalidDim { requested: usize, dim: usize },
  #[error("dense module activation `{0}` is not supported; expected Identity or Tanh")]
  UnsupportedDenseActivation(String),
  /// Six sentence-transformers pooling modes exist and candding implements three; the other three return a
  /// different vector from a mean, so a repository that asks for one is refused rather than pooled as a mean.
  #[error(
    "pooling mode `{0}` is not implemented; candding pools `pooling_mode_cls_token`, `pooling_mode_mean_tokens` or `pooling_mode_lasttoken`"
  )]
  UnsupportedPooling(String),
  /// A `modules.json` type candding does not run cannot be skipped: it sits in the pipeline the repository
  /// publishes and the vectors it produces are part of the model's output.
  #[error(
    "modules.json entry `{0}` is not implemented; candding runs Transformer, Pooling, Dense and Normalize modules"
  )]
  UnsupportedModule(String),
  /// A `modules.json` type only the sparse pipeline runs, reached through the dense one: `prithivida/Splade_PP_en_v1` publishes exactly two such types and no `Dense` module at all, so a caller who reaches this from `TextEmbeddingBuilder` needs to learn what to do from the message alone, not just that the module was refused.
  #[error(
    "modules.json entry `{0}` is a sparse-pipeline module; this repository publishes a sparse pipeline — load it with SparseTextEmbedding's builder instead of TextEmbedding's"
  )]
  SparseOnlyModule(String),
  /// `SparseHead::MiniCoil` needs its own per-word matrix, vocabulary and stopword list beyond the encoder's own
  /// config and weights (`models::MiniCoilFiles`), and nothing upstream can invent those paths: an id resolved
  /// through the registry always supplies them (`registry::sparse::SparseEntry::head_source`), so this is reached
  /// only by a caller-supplied `SparseDescriptor` override that names `SparseHead::MiniCoil` without also
  /// pointing at a second repository to read them from.
  #[error(
    "SparseHead::MiniCoil needs its own per-word matrix, vocabulary and stopword list from a second repository, and this descriptor names none — supply one through SparseTextEmbeddingBuilder::descriptor with a head_source, or use a registered id"
  )]
  MissingHeadSource,
  /// `SparseHead::Bm25` names a head with no encoder, no device, no dtype and no weights of any kind
  /// (`registry::sparse::SparseComputation::Computed`), so `SparseTextEmbeddingBuilder::build` and
  /// `models::load_sparse` both refuse it before pretending to load anything for it. `hint` names the real entry
  /// point rather than leaving a caller to find it from the error message's own prose alone.
  #[error(
    "`{hint}` computes bm25 directly, with no device or dtype and no weights to load — SparseTextEmbedding's builder is for a head that runs a real encoder, which this one does not"
  )]
  ComputedSparseModel { hint: String },
  /// `MultiVectorEntry::projection_in`/`MultiVectorDescriptor::projection_in` names the encoder hidden size a
  /// checkpoint's projection reads, and nothing computes from it directly (the projection's own shape comes from
  /// `projection_out` and the tensor `VarBuilder` actually reads), so a typo there would otherwise change nothing
  /// at runtime and fail no test. Both multi-vector heads check it against the encoder's own real hidden size at
  /// load time instead — `M3Colbert` against `colbert_linear.pt`'s own weight shape, `StanfordColbert` against
  /// the encoder config's `hidden_size` — and refuse here rather than silently publish a wrong number on the
  /// catalog page.
  #[error(
    "declared projection_in {declared} does not match the encoder's real hidden size {actual}: the registry entry and the checkpoint's own weights disagree"
  )]
  ProjectionInMismatch { declared: usize, actual: usize },
  /// `StanfordColbert::select_query_rows` keeps every position unconditionally, correct only when the query was
  /// tokenized to the checkpoint's own fixed width and padded with `[MASK]` past its real content
  /// (`embed::multi_vector::build::build_query_tokenizer`, gated on `MultiVectorDescriptor::query_length` being
  /// `Some`). A descriptor that names `MultiVectorHead::StanfordColbert` with `query_length: None` would instead
  /// build an ordinary batch-longest `[PAD]` tokenizer, and every pad row would then count toward `MaxSim` as if
  /// it were real content, with no error and a plausible-looking score — refused here instead of left to produce
  /// one.
  #[error(
    "model `{model}` runs MultiVectorHead::StanfordColbert, which requires MultiVectorDescriptor::query_length to build a fixed-length, `[MASK]`-padded query tokenizer; this descriptor names none"
  )]
  MissingQueryLength { model: String },
  #[error("tensor `{name}` is missing from `{file}`")]
  MissingTensor { file: PathBuf, name: String },
  #[error("dense modules on disk {found:?} do not match the descriptor's {expected:?}")]
  DenseMismatch {
    expected: Vec<String>,
    found: Vec<String>,
  },
  #[error("missing file `{0}` in model directory")]
  MissingFile(PathBuf),
  /// Every other reason `weights::npy::read` refuses a file: the magic bytes are missing, the format version
  /// is not 1.x or 2.x, or the file ends before the header its own header-length field promises could be read.
  /// These are structural problems with the header itself, not a value inside it, so one variant with a free
  /// reason string covers them rather than a family of near-duplicate ones.
  #[error("`{file}` is not a readable numpy array file: {reason}")]
  NpyHeader { file: PathBuf, reason: String },
  /// A numpy array stored in Fortran (column-major) order. candding's reader only assembles C (row-major) bytes
  /// into a tensor, and doing that over Fortran-ordered data would read every value into the wrong position
  /// while still producing a tensor of the right shape — wrong numbers with nothing to signal it, which is why
  /// this is refused outright rather than silently transposed.
  #[error(
    "`{0}` stores its array in fortran (column-major) order; candding reads only C (row-major) order and refuses rather than silently transposing"
  )]
  NpyFortranOrder(PathBuf),
  /// A `descr` whose type character and size this reader does not map to a candle `DType`. Only the dtypes
  /// candle already stores as plain Rust primitives are read (`f4`, `f8`, `i2`, `i4`, `i8`, `u1`, `u4`); candle's
  /// `F16` and `BF16` need the `half` crate, which nothing else in candding depends on, so a file declaring one
  /// of those is refused by name rather than pulled in a dependency this reader alone would need.
  #[error(
    "`{file}` declares numpy dtype `{descr}`, which this reader does not map to a candle tensor dtype"
  )]
  NpyUnsupportedDtype { file: PathBuf, descr: String },
  /// A `descr` byte-order character this reader does not handle: `>` (big-endian) outright, or `|` (not
  /// applicable) on a dtype wider than one byte, where it cannot be applicable. `<` and `=` are both read as
  /// little-endian, `=` on the assumption that the file was written on a little-endian machine, true of every
  /// platform candding targets.
  #[error(
    "`{file}` declares byte order `{order}` in dtype `{descr}`; this reader only reads little-endian (`<`) or native (`=`) arrays, plus `|` for single-byte dtypes"
  )]
  NpyUnsupportedByteOrder {
    file: PathBuf,
    order: char,
    descr: String,
  },
  /// The header's `shape` and `descr` together imply a byte count the data section does not have, in either
  /// direction. Trusting the header's shape without checking would either read past the real data into
  /// whatever follows it, or leave real bytes unread, both silent; refusing is the only choice that cannot
  /// answer with numbers the file does not actually hold.
  #[error(
    "`{file}` declares shape {shape:?} but its data section holds {actual_bytes} bytes, not the {expected_bytes} its shape and dtype require"
  )]
  NpyShapeMismatch {
    file: PathBuf,
    shape: Vec<usize>,
    expected_bytes: usize,
    actual_bytes: usize,
  },
  /// The refetch is the remedy for a registered id, whose entry knows the weight format. It is not the remedy for
  /// anything else: the fetch keys its include patterns off `registry::weights_format`, which answers
  /// `Safetensors` for an id the catalog does not carry, so a pickle-only repository reached through a
  /// caller-supplied descriptor or a local directory downloads the configuration without the weights and a
  /// refetch reproduces exactly this state.
  #[error(
    "no weights in `{0}`: expected `model.safetensors`, `model.safetensors.index.json` or `pytorch_model.bin`. A snapshot fetched before its entry was registered can hold the configuration without the weights; delete that directory and fetch the model again. That does not help a repository whose only weights are a torch pickle and whose id the catalog does not carry: the fetch asks for safetensors unless an entry declares the pickle format, so a refetch reproduces this. Add the file to that directory yourself with `hf download <repo> --include \"pytorch_model.bin\" --local-dir {0}`, which is what a bare `hf download` will not do: without it the file lands in the hub cache rather than here"
  )]
  MissingWeights(PathBuf),
  #[error("model directory `{0}` does not exist")]
  MissingDir(PathBuf),
  #[error("tokenizer error: {0}")]
  Tokenizer(String),
  /// `EncoderInput.lengths` carries one real-token count per batch row, and the mask builders and mean pooling
  /// read it as such; a slice of another length would either index past the batch or, worse, be read as "every row
  /// is full" and drop the padding mask entirely.
  #[error(
    "{lengths} lengths for a batch of {rows} rows: EncoderInput needs one real-token length per row"
  )]
  LengthsMismatch { lengths: usize, rows: usize },
  /// The tokenizers crate subtracts the added special tokens from `max_length` unchecked, which panics in a debug
  /// build and wraps to a budget of about 2^64 tokens in a release one.
  #[error(
    "max_length {requested} is below the minimum {minimum} for this tokenizer: its post-processor adds {added} special tokens to every text, and one real token has to fit beside them"
  )]
  MaxLengthTooSmall {
    requested: usize,
    minimum: usize,
    added: usize,
  },
  /// `MaxLengthTooSmall` for a (query, document) pair, which carries more special tokens than one text.
  #[error(
    "max_length {requested} is below the minimum {minimum} for a (query, document) pair with this tokenizer: its post-processor adds {added} special tokens to every pair, and one real token has to fit beside them"
  )]
  PairMaxLengthTooSmall {
    requested: usize,
    minimum: usize,
    added: usize,
  },
  /// `MaxLengthTooSmall` for a prompt template, whose fixed prefix and suffix every prompt carries whole.
  #[error(
    "max_length {requested} is below the minimum {minimum} for the {template} prompt template with this tokenizer: its fixed prefix is {prefix} tokens and its suffix {suffix}, and one content token has to fit between them"
  )]
  PromptMaxLengthTooSmall {
    requested: usize,
    minimum: usize,
    template: String,
    prefix: usize,
    suffix: usize,
  },
  /// A rendered prompt whose ids do not end in the ids the template's suffix encodes to alone: the tokenizer merges
  /// the suffix into the text before it, or the rendering and the template disagree, so the cut cannot restore it.
  #[error(
    "the {template} prompt does not end in its suffix ids with this tokenizer: expected {expected:?}, found {found:?}; this tokenizer does not keep the template's suffix apart from the text before it"
  )]
  PromptSuffixMismatch {
    template: String,
    expected: Vec<u32>,
    found: Vec<u32>,
  },
  /// A windowed input whose query cap leaves no room for a query token beside a text's special tokens, or whose
  /// `max_length` is below twice the cap, which the reference's own `rerank` asserts, or leaves no document token.
  #[error(
    "a windowed input needs a query cap above the special tokens a query gets and a max_length of at least twice the cap with room for a document token; got query cap {query_cap} and max_length {max_length}"
  )]
  WindowedLengthsTooSmall { max_length: usize, query_cap: usize },
  /// An instruction handed to a reranker whose input is a segment pair: the pair has no slot to put it in, and
  /// scoring the pair without it would silently drop what the caller asked for.
  #[error(
    "model `{model}` reads a (query, document) segment pair, which has no instruction slot; only a prompt reranker takes an instruction"
  )]
  InstructionOnPairInput { model: String },
  /// The logit-score head reads its two rows from the token embedding table when `config.json` says the output
  /// projection is tied to it; a tied checkpoint that also carries an `lm_head.weight` leaves two matrices to read
  /// the logits from, and nothing in the files says which one the checkpoint was trained with.
  #[error(
    "config.json says tie_word_embeddings is true, and the weights also carry an lm_head.weight: the logit-score head cannot tell which matrix produces the logits"
  )]
  TiedEmbeddingsWithLmHead,
  /// An untied checkpoint's logits come from its own `lm_head.weight`; reading the embedding rows in its place
  /// would miss the Qwen3-Reranker-8B's scores by up to 10.86 (`.superpowers/sdd/phase-5b-facts.md` §7).
  #[error(
    "config.json says tie_word_embeddings is false, and the weights carry no lm_head.weight: an untied checkpoint's logits come from that matrix"
  )]
  MissingLmHead,
  /// A registry entry's `Unembedding` and the checkpoint's own `tie_word_embeddings` disagree: the head would read its
  /// two rows from another matrix than the one the entry was verified with.
  #[error(
    "the entry says the logit-score head's unembedding is {declared}, but config.json says tie_word_embeddings is {tie_word_embeddings}"
  )]
  UnembeddingDisagreesWithConfig {
    declared: String,
    tie_word_embeddings: bool,
  },
  /// A flash checkpoint's entry and its `config.json` name different position schemes, or one names none: the
  /// family's two implementation repositories default `position_embedding_type` differently.
  #[error(
    "the entry declares {declared} positions and config.json's position_embedding_type is {config}: a flash checkpoint loads only when both name the same scheme"
  )]
  PositionSchemeDisagreesWithConfig { declared: String, config: String },
  /// A logit-score token id the checkpoint's vocabulary does not reach.
  #[error("logit-score token id {token_id} is outside the vocabulary of {vocab_size} tokens")]
  LogitTokenOutOfRange { token_id: u32, vocab_size: usize },
  #[error("config error: {0}")]
  Config(#[from] serde_json::Error),
  #[error(transparent)]
  Candle(#[from] candle_core::Error),
  #[error(transparent)]
  Io(#[from] std::io::Error),
  #[error("device error: {0}")]
  Device(String),
}

pub type Result<T> = std::result::Result<T, CanddingError>;
