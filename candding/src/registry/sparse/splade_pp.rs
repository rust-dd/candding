use crate::models::SparseHead;
use crate::registry::DtypeSupport;
use crate::registry::Family;
use crate::registry::Support;
use crate::registry::WeightsFormat;
use crate::registry::sparse::entry::SparseComputation;
use crate::registry::sparse::entry::SparseEntry;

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
///
/// `naver/splade-code-06B`'s registration in this same commit moved the file's own total again: the same two
/// commands print 44/44 today, not 32/32, because that entry adds a third module set's own twelve tests (five
/// F32, `splade_code_batch_tolerance`'s own one, three F16, three BF16 — see that entry's own comment for the
/// fresh transcript, 2160.73s on CPU and 72.59s on Metal) beside the 32 both paragraphs above measured. This
/// entry's own eleven (`splade`, `splade_f16`, `splade_bf16`) are not among them, unmoved by a sibling entry
/// landing in the same file — the isolated timings just above still hold. That 44 is not 44 reference
/// comparisons either: sixteen of them compute a real forward pass on the CPU (this entry's own five, `bge_m3`'s
/// own five, `splade_code`'s own five, and `splade_code_batch_tolerance`'s one, which compares against itself
/// rather than a reference) and eighteen pass by asserting `SparseTextEmbeddingBuilder::build()` refuses — this
/// entry's own six, `splade_f16` and `splade_bf16`, among them on both devices; the remaining ten are harness
/// unit tests that never load a model. On Metal, `bge_m3_f16` and `bge_m3_bf16` join the computing side instead
/// of refusing, so twenty-two compute file-wide and twelve refuse — this entry's own six refusals are unchanged
/// on either device.
///
/// **The two paragraphs above describe a command `golden_sparse` no longer runs as written.** Phase 3c Part 4
/// added a fourth entry (`registry::sparse::MINICOIL_V1`) to this same file, and a whole-file processor run —
/// the exact `cargo test -p candding --features model-tests --test golden_sparse -- --test-threads=1` quoted
/// above — was killed twice by the memory guard on the same machine, both times at `splade_code`'s own module
/// boundary: every `golden_sparse!`/`golden_sparse_dtype!` module caches its own loaded model in a `OnceLock`
/// that lives for the whole process, so residency accumulates across modules rather than releasing between
/// them, and a fourth model only made that worse. `justfile`'s `test-models`/`test-metal` now loop one module
/// per process instead (`SPARSE_MODULES`'s own comment there names why), the same shape `test-qwen3-large`
/// already used for the two large Qwen3 models. There is no longer a single whole-file transcript for this
/// catalog to quote; this entry's own three modules are re-verified against that split, on 2026-09-17: `cargo
/// test -p candding --features model-tests --test golden_sparse splade:: -- --test-threads=1` (and the same
/// shape with `splade_f16::`/`splade_bf16::`) pass on the processor. On the accelerator, each module was
/// actually run per process this time rather than assumed from the whole-file figures above —
/// `CANDDING_TEST_DEVICE=auto cargo test -p candding --features metal,model-tests --test golden_sparse <module>
/// -- --test-threads=1`: `splade::` (5 passed; 0 failed, 5.01s), `splade_f16::` (3 passed; 0 failed, 3.46s) and
/// `splade_bf16::` (3 passed; 0 failed, 3.26s) — `splade` computes for real on both devices exactly as the F32
/// figures above already measured, `splade_f16`/`splade_bf16` still take the refusal path on both, unmoved.
pub(super) const SPLADE_PP_EN_V1: SparseEntry = SparseEntry {
  id: "prithivida/Splade_PP_en_v1",
  family: Some(Family::Bert),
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
  head_source: None,
  head_revision: None,
  computation: SparseComputation::Encoded,
};
