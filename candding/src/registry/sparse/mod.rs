//! The sparse catalog: parallel to `registry`'s dense one, with its own descriptor and its own `all`, `lookup`
//! and `by_phase` rather than shared ones, since a sparse row's shape has no `dim`, `pooling` or `normalize` to
//! share.

mod entry;

use candle_core::DType;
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
/// Verified on 2026-09-16, against this exact commit: `cargo test -p candding --features model-tests --test
/// golden_sparse -- --test-threads=1` and `CANDDING_TEST_DEVICE=auto cargo test -p candding --features
/// metal,model-tests --test golden_sparse -- --test-threads=1` — both pasteable as written, both pass this
/// entry's three modules (`splade`, `splade_f16`, `splade_bf16`) in full: 32/32 on CPU in 771.36s, 32/32 on
/// Metal in 35.86s (transcripts in `task-7-report.md`'s fix-round section). F32 clears every one of the nine
/// fixtures on both devices, max-abs noise ≤5.5e-5 against a 1e-4 ceiling.
///
/// F16 and BF16 are `Unsupported`, not loosened. Both were measured once with a real forward pass, before this
/// status existed and while both entries were still `Pending`: CPU's F16 run missed at its first-checked
/// fixture, `short`, max-abs 3.30e-2 against a 5e-3 ceiling; a full nine-fixture sweep on Metal put F16's own
/// worst case at 6.68e-3 on `batch_b` (Jaccard 0.9615-1.0000, cosine ≥0.999996) and BF16's at 5.17e-2 on
/// `multilingual` (Jaccard 0.9259-1.0000, cosine ≥0.999412) — both threshold misses, not direction misses, and
/// CPU's own figure is roughly seven times worse than the PyTorch reference implementation's own worst F16
/// max-abs (`facts.md` section 8.3, a genuine `SparseEncoder` run rather than a reimplementation), matching this
/// codebase's already-documented candle CPU F16 matmul accumulation (the dense registry's `Tolerance::HALF`
/// comment) and exposed here by a table calibrated ten times tighter than that one. Once `Unsupported` was
/// recorded, `sparse_dtype_runs_on` turns each dtype's own module into a refusal check rather than a real run —
/// exactly what the commands above still show today: a clean pass because the builder correctly refuses
/// `F16`/`BF16`, not because the figures above are being remeasured on every run.
///
/// Phase 3b Part 2 gives `SparseEntry` the per-device split `accel_only_dtypes`, mirroring the dense registry's
/// own field, but it does not rescue this entry: Metal's own F16 sweep above already misses two of the nine
/// fixtures on its own terms (6.68e-3 on `batch_b`, 5.09e-3 on `batch_c`, against the same 5e-3 ceiling the
/// accelerator form of `SparseTolerance::F16` still carries), so F16 stays `Unsupported` on both devices rather
/// than becoming accelerator-only, and `accel_only_dtypes` is empty here — unlike bge-m3's, whose Metal F16 is
/// clean; see that entry's own comment. The split recovers one model's status, not both.
///
/// Re-verified on 2026-09-17 against this split landing, the same two commands: 32/32 on both devices again
/// (CPU took 1013.96s under a concurrent process's load on this shared machine rather than the original
/// 771.36s; Metal took 28.08s). `splade_f16` and `splade_bf16` isolated alone (`-- splade_f16` /
/// `-- splade_bf16`) finish in 0.00s on the CPU and around 1s on Metal — Metal's own per-process device-init
/// floor, not a weight load — on both devices, confirming both still take the refusal path rather than compute:
/// this entry's own status did not move.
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
  accel_only_dtypes: &[],
};

/// A second row for `BAAI/bge-m3`'s repository id, beside the untouched dense entry in `xlm_roberta.rs` — one
/// set of encoder weights, two independently statused catalog entries, the shape this repository actually has.
/// The head is `sparse_linear.pt` (3516 bytes, `Linear(1024, 1)`, published as float16), loaded the way
/// `models::sparse::m3` documents; `default_max_length` matches the dense entry's own 8192.
///
/// The `whitespace` fixture (`"   \n\t  "`) is a documented, expected disagreement, not a defect: the published
/// `tokenizer.json` candding replays gives it three ids and one non-zero entry (index 6, weight ≈0.0273), while
/// this entry's own reference — generated through plain `AutoTokenizer`, the library FlagEmbedding itself uses,
/// not a `tokenizer.json` replay — gives two ids and an all-zero vector. This is carried as fixture data rather
/// than papered over: `sparse_meta.json`'s `expected_divergence` names row 4 with both recorded counts
/// (candding 1, reference 0), and `assert_sparse_row` *requires* this specific disagreement rather than skipping
/// the row — if the two tokenizers ever agree, the check fails and says the annotation is stale, instead of
/// silently starting to compare the row against a tolerance column it has never been measured against. It is
/// not fixed by loosening a tolerance, because it was never a numeric disagreement.
///
/// Verified on 2026-09-16, against this exact commit: `cargo test -p candding --features model-tests --test
/// golden_sparse -- --test-threads=1` and `CANDDING_TEST_DEVICE=auto cargo test -p candding --features
/// metal,model-tests --test golden_sparse -- --test-threads=1` — both pasteable as written, both pass this
/// entry's three modules (`bge_m3`, `bge_m3_f16`, `bge_m3_bf16`) in full, whitespace row included: 32/32 on CPU
/// in 771.36s, 32/32 on Metal in 35.86s. On CPU only `bge_m3` itself computes anything: `bge_m3_f16` and
/// `bge_m3_bf16` both take the refusal path there, so that 32/32 is a clean pass because the builder correctly
/// refuses, not because every module was remeasured on every run — the same disclosure SPLADE's entry above
/// makes. F32 clears the other eight fixtures at noise level on both devices, max-abs ≤2.1e-6. BF16 runs on
/// Metal only (candle has no CPU BF16 matmul at all) and clears the same eight fixtures for real, today,
/// through the command above — not only historically: Jaccard 1.0, cosine ≥0.999645, max-abs 3.44e-2 against a
/// 5e-2 ceiling, worst on `long`.
///
/// F16 is accelerator-only and `Verified` there, Phase 3b Part 2's own split, `accel_only_dtypes` below: on
/// Metal it clears the same eight fixtures too (Jaccard 1.0, cosine ≥0.999999, max-abs 1.2e-3 against 5e-3),
/// measured once before this status existed, while both entries were still `Pending`. On CPU it missed,
/// panicking on `long` at max-abs 2.72e-2 — unrelated to the whitespace row, and again candle's
/// already-documented CPU F16 matmul accumulation, exposed here by a table ten times tighter than the dense
/// registry's own — which is exactly the combination `accel_only_dtypes` exists to record: `dtype_needs_accelerator`
/// refuses F16 on the CPU and the registry keeps `Verified` on the Metal evidence alone, unlike SPLADE's F16,
/// whose own Metal run also misses on its own terms and stays `Unsupported` everywhere; see that entry's own comment.
///
/// Re-verified on 2026-09-17 against this split landing, the same two commands: 32/32 on both devices again
/// (CPU took 1013.96s under a concurrent process's load on this shared machine rather than the original
/// 771.36s; Metal took 28.08s). `bge_m3_f16` isolated alone (`-- bge_m3_f16`) now finishes in 0.01s on the CPU —
/// `CanddingError::UnsupportedOnDevice`, the refusal path, before this split it refused everywhere the same way
/// SPLADE's F16 still does — and in 6.64s on Metal, a real weight load and forward pass this time, comparable to
/// `bge_m3_bf16` isolated alone at 8.14s on Metal (unchanged, still real) and to `splade_f16` isolated alone at
/// 1.05s on Metal (a refusal; the gap is Metal's own device-init floor, not a weight load).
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
    f16: Support::Verified,
    bf16: Support::Verified,
  },
  license: "MIT",
  size_gb: 2.27,
  phase: 3,
  weights: WeightsFormat::Pickle,
  gated: false,
  accel_only_dtypes: &[DType::F16],
};

/// Sparse entries land already proven: each one's golden run is what earns it a place here, the same rule the
/// dense registry follows for every entry it carries.
const ENTRIES: &[SparseEntry] = &[SPLADE_PP_EN_V1, BGE_M3_SPARSE];

/// Every registered sparse entry, in registration order.
pub fn all() -> Vec<SparseDescriptor> {
  ENTRIES.iter().map(SparseEntry::descriptor).collect()
}

fn entry_for(id: &str) -> Option<&'static SparseEntry> {
  ENTRIES
    .iter()
    .find(|entry| entry.id.eq_ignore_ascii_case(id))
}

/// Case-insensitive lookup by repository id.
pub fn lookup(id: &str) -> Option<SparseDescriptor> {
  entry_for(id).map(SparseEntry::descriptor)
}

/// Whether a registered sparse id computes `dtype` correctly only on an accelerator, mirroring
/// `registry::dtype_needs_accelerator` for the sparse catalog: `DtypeSupport` is per dtype and `Support` is per
/// device with no cross product between them, so this is the one combination neither can express on its own; an
/// id outside the sparse registry has no entry to consult and is assumed fine, exactly as the dense function
/// assumes for an id outside its own registry.
pub fn dtype_needs_accelerator(id: &str, dtype: DType) -> bool {
  entry_for(id).is_some_and(|entry| entry.accel_only_dtypes.contains(&dtype))
}

/// Every registered sparse entry for a phase, in registration order — the signature `registry::by_phase`
/// already has, so a caller that wants one phase from both catalogs (`fetch phase:<n>`, `list-models --phase`)
/// can query them identically instead of special-casing which registry a filter applies to.
pub fn by_phase(phase: u8) -> Vec<SparseDescriptor> {
  ENTRIES
    .iter()
    .filter(|entry| entry.phase == phase)
    .map(SparseEntry::descriptor)
    .collect()
}
