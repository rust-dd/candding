//! The sparse catalog: parallel to `registry`'s dense one, with its own descriptor and its own `all`/`lookup`
//! rather than a shared one, since a sparse row's shape has no `dim`, `pooling` or `normalize` to share.

mod entry;

pub use entry::SparseDescriptor;
use entry::SparseEntry;

use super::DtypeSupport;
use super::Family;
use super::Support;
use super::WeightsFormat;
use crate::models::SparseHead;

/// `prithivida/Splade_PP_en_v1` publishes no safetensors: its only weights are the 438 131 062-byte pickle
/// `pytorch_model.bin`, and its MLM head's own parameters (`cls.predictions.*`) live inside that same file, tied
/// to the embedding table (`models::sparse::splade`'s own doc explains the tie and the chunked maximum).
/// `default_max_length` is the model's own `config.json` `max_position_embeddings` (512), deliberately not the
/// published `tokenizer.json`'s baked-in 128-token truncation; the generated reference's own `long` fixture
/// reaches exactly 512 tokens, confirming the 128-token trap was never reached.
///
/// Verified on 2026-09-16: F32 clears every one of the nine fixtures on both CPU and Metal (`cargo test -p
/// candding --features model-tests --test golden_sparse "splade::" -- --test-threads=1`, then the same filter
/// under `CANDDING_TEST_DEVICE=auto`), max-abs noise ≤5.5e-5 against a 1e-4 ceiling. F16 and BF16 were run the
/// same way, over the `splade_f16`/`splade_bf16` modules, and are recorded `Unsupported`, not loosened, because
/// each missed the max-abs column on every device it can reach: CPU's F16 run panics at its first-checked
/// fixture, `short`, max-abs 3.30e-2 against a 5e-3 ceiling; a full nine-fixture sweep on Metal put F16's own
/// worst case at 6.68e-3 on `batch_b` (Jaccard still 0.9615-1.0000, cosine ≥0.999890) and BF16's at 5.17e-2 on
/// `multilingual` (Jaccard 0.9259-1.0000, cosine ≥0.999907) — both threshold misses, not direction misses, and
/// CPU's own figure matches this codebase's already-documented candle CPU F16 matmul accumulation (the dense
/// registry's `Tolerance::HALF` comment), exposed here by a tighter table than the dense one calibrates for.
/// `SparseEntry` carries one status per dtype with no per-device split the way the dense registry's
/// `accel_only_dtypes` gives it, so a genuine Metal-only pass cannot become a partial `Verified` here; a future
/// task adding that split would find F16 already clears every fixture but two on Metal.
const SPLADE_PP_EN_V1: SparseEntry = SparseEntry {
  id: "prithivida/Splade_PP_en_v1",
  family: Family::Bert,
  head: SparseHead::SpladeMlm,
  vocab_size: 30522,
  default_max_length: 512,
  cpu: Support::Verified,
  metal: Support::Verified,
  cuda: Support::Untested,
  dtypes: DtypeSupport {
    f32: Support::Verified,
    f16: Support::Unsupported,
    bf16: Support::Unsupported,
  },
  license: "Apache-2.0",
  size_gb: 0.44,
  phase: 3,
  weights: WeightsFormat::Pickle,
  gated: false,
};

/// A second row for `BAAI/bge-m3`'s repository id, beside the untouched dense entry in `xlm_roberta.rs` — one
/// set of encoder weights, two independently statused catalog entries, the shape this repository actually has.
/// The head is `sparse_linear.pt` (3516 bytes, `Linear(1024, 1)`, published as float16), loaded the way
/// `models::sparse::m3` documents; `default_max_length` matches the dense entry's own 8192.
///
/// The `whitespace` fixture (`"   \n\t  "`) is a documented, expected disagreement, not a defect: the published
/// `tokenizer.json` candding replays gives it three ids and one non-zero entry (index 6, weight ≈0.0273), while
/// this entry's own reference — generated through plain `AutoTokenizer`, the library FlagEmbedding itself uses,
/// not a `tokenizer.json` replay — gives two ids and an all-zero vector. At F32, on both CPU and Metal, this is
/// the suite's only failing fixture of nine (`actual 1 nnz, expected 0 nnz`); the other eight match to noise
/// level, max-abs ≤2.1e-6. It is not fixed by loosening a tolerance, because it is not a numeric disagreement.
///
/// Verified on 2026-09-16: F32 clears the eight fixtures above on both CPU and Metal (`cargo test -p candding
/// --features model-tests --test golden_sparse "bge_m3::" -- --test-threads=1`, then the same filter under
/// `CANDDING_TEST_DEVICE=auto`). BF16 runs on Metal only (candle has no CPU BF16 matmul at all) and clears the
/// same eight fixtures: Jaccard 1.0, cosine ≥0.999645, max-abs 3.44e-2 against a 5e-2 ceiling, worst on `long`.
/// F16 clears them on Metal too (max-abs 1.2e-3 against 5e-3) but misses on CPU, where it panics on `long` at
/// max-abs 2.72e-2 — unrelated to the whitespace disagreement, and again candle's already-documented CPU F16
/// matmul accumulation, exposed here by a tighter table than the dense one calibrates for. `SparseEntry` carries
/// one status per dtype with no per-device split, so `dtypes.f16` records `Unsupported` rather than a
/// Metal-only pass; a future task adding that split would find F16 already clears every fixture but the
/// documented one there.
const BGE_M3_SPARSE: SparseEntry = SparseEntry {
  id: "BAAI/bge-m3",
  family: Family::XlmRoberta,
  head: SparseHead::M3Linear,
  vocab_size: 250002,
  default_max_length: 8192,
  cpu: Support::Verified,
  metal: Support::Verified,
  cuda: Support::Untested,
  dtypes: DtypeSupport {
    f32: Support::Verified,
    f16: Support::Unsupported,
    bf16: Support::Verified,
  },
  license: "MIT",
  size_gb: 2.27,
  phase: 3,
  weights: WeightsFormat::Pickle,
  gated: false,
};

/// Sparse entries land already proven: each one's golden run is what earns it a place here, the same rule the
/// dense registry follows for every entry it carries.
const ENTRIES: &[SparseEntry] = &[SPLADE_PP_EN_V1, BGE_M3_SPARSE];

/// Every registered sparse entry, in registration order.
pub fn all() -> Vec<SparseDescriptor> {
  ENTRIES.iter().map(SparseEntry::descriptor).collect()
}

/// Case-insensitive lookup by repository id.
pub fn lookup(id: &str) -> Option<SparseDescriptor> {
  ENTRIES
    .iter()
    .find(|entry| entry.id.eq_ignore_ascii_case(id))
    .map(SparseEntry::descriptor)
}
