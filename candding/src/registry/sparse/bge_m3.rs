use candle_core::DType;

use crate::models::SparseHead;
use crate::registry::DtypeSupport;
use crate::registry::Family;
use crate::registry::Support;
use crate::registry::WeightsFormat;
use crate::registry::sparse::entry::SparseComputation;
use crate::registry::sparse::entry::SparseEntry;

/// A second row for `BAAI/bge-m3`'s repository id, beside the untouched dense entry in `xlm_roberta.rs` — one
/// set of encoder weights, two independently statused catalog entries, the shape this repository actually has.
/// The head is `sparse_linear.pt` (3516 bytes, `Linear(1024, 1)`, published as float16), loaded the way
/// `models::sparse::m3` documents; `default_max_length` matches the dense entry's own 8192.
///
/// The `whitespace` fixture (`"   \n\t  "`) used to be a documented, required disagreement between this entry's
/// own reference and candding: through Phase 5a, this reference tokenized through plain `AutoTokenizer`, the
/// same class FlagEmbedding's own `M3Embedder` uses, which gives two ids and an all-zero vector for this input,
/// where the published `tokenizer.json` candding replays gives three ids and one non-zero entry (index 6, weight
/// ≈0.0273). That made this the one sparse or multi-vector reference in the catalog not pinned to the published
/// file, against the dense catalog's own five references and, since Phase 5a Part 3, the rerank path too — an
/// exception nobody had actually chosen between reasoned alternatives, per `tokenizer-path-facts.md`'s own
/// finding. The reference now loads `tokenizer.json` the same way (`scripts/gen_reference.py`'s `run_sparse`,
/// the `hf_hub_download` plus `HfTokenizer.from_file` pattern `run_rerank` already used), so the two sides agree
/// on the `whitespace` row like every other row; `sparse_meta.json` carries no `expected_divergence` for this
/// checkpoint any more, and `assert_sparse_row` compares row 4 the ordinary way, through `assert_sparse_close`.
///
/// This makes the golden suite internally consistent; it does not make candding match a live `FlagEmbedding`
/// call. `AutoTokenizer` is still what `M3Embedder` and `FlagReranker` both actually tokenize with
/// (`tokenizer-path-facts.md` §3, read from each library's own installed source, not assumed), so a live call
/// through either one still disagrees with candding's own output on this tokenizer family — `BAAI/bge-m3` here,
/// `intfloat/multilingual-e5-small` on the dense side, `BAAI/bge-reranker-base` on the rerank side — if and only
/// if an input's normalized form ends in whitespace or is whitespace-only, and always by exactly one trailing
/// token; ordinary prose agrees on both sides. `BAAI/bge-reranker-v2-m3` is not in that list: its published
/// `tokenizer.json` strips trailing whitespace, and it agrees with `AutoTokenizer` on every input of the same
/// corpus (`.superpowers/sdd/phase-5a-part-5/13-tokenizer-rule-rerankers.txt`).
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
/// registry's own — which is exactly the combination `accel_only_dtypes` exists to record: the descriptor's own
/// per-device row refuses F16 on the CPU and the registry keeps `Verified` on the Metal evidence alone, unlike
/// SPLADE's F16, whose own Metal run also misses on its own terms and stays `Unsupported` everywhere; see that
/// entry's own comment.
///
/// Re-verified on 2026-09-17 against this split landing, the same two commands: 32/32 on both devices again
/// (CPU took 1013.96s under a concurrent process's load on this shared machine rather than the original
/// 771.36s; Metal took 28.08s). `bge_m3_f16` isolated alone (`-- bge_m3_f16`) now finishes in 0.01s on the CPU —
/// `CanddingError::UnsupportedOnDevice`, the refusal path, before this split it refused everywhere the same way
/// SPLADE's F16 still does — and in 6.64s on Metal, a real weight load and forward pass this time, comparable to
/// `bge_m3_bf16` isolated alone at 8.14s on Metal (unchanged, still real) and to `splade_f16` isolated alone at
/// 1.05s on Metal (a refusal; the gap is Metal's own device-init floor, not a weight load).
///
/// `naver/splade-code-06B`'s registration in this same commit moved the file's own total again: the same two
/// commands print 44/44 today, not 32/32, because that entry adds a third module set's own twelve tests (five
/// F32, `splade_code_batch_tolerance`'s own one, three F16, three BF16 — see that entry's own comment for the
/// fresh transcript, 2160.73s on CPU and 72.59s on Metal) beside the 32 both paragraphs above measured. This
/// entry's own eleven (`bge_m3`, `bge_m3_f16`, `bge_m3_bf16`) are not among them, unmoved by a sibling entry
/// landing in the same file — the isolated timings just above still hold. That 44 is not 44 reference
/// comparisons either: sixteen of them compute a real forward pass on the CPU (this entry's own five, `splade`'s
/// own five, `splade_code`'s own five, and `splade_code_batch_tolerance`'s one, which compares against itself
/// rather than a reference) and eighteen pass by asserting a refusal — this entry's own six, `bge_m3_f16` and
/// `bge_m3_bf16`, among them there. On Metal this entry's own `bge_m3_f16` and `bge_m3_bf16` join the computing
/// side instead, so twenty-two compute file-wide and only twelve refuse, none of them this entry's own; the
/// remaining ten are harness unit tests that never load a model, unchanged on either device.
///
/// **The two paragraphs above describe a command `golden_sparse` no longer runs as written.** Phase 3c Part 4
/// added a fourth entry (`registry::sparse::MINICOIL_V1`) to this same file, and a whole-file processor run —
/// the exact `cargo test -p candding --features model-tests --test golden_sparse -- --test-threads=1` quoted
/// above — was killed twice by the memory guard on the same machine, both times at `splade_code`'s own module
/// boundary: every `golden_sparse!`/`golden_sparse_dtype!` module caches its own loaded model in a `OnceLock`
/// that lives for the whole process, so residency accumulates across modules rather than releasing between
/// them (this entry's own three dtype copies alone, F32 plus F16 plus BF16, are the single largest contributor
/// to that residency), and a fourth model only made it worse. `justfile`'s `test-models`/`test-metal` now loop
/// one module per process instead (`SPARSE_MODULES`'s own comment there names why), the same shape
/// `test-qwen3-large` already used for the two large Qwen3 models. There is no longer a single whole-file
/// transcript for this catalog to quote; this entry's own three modules are re-verified against that split, on
/// 2026-09-17: `cargo test -p candding --features model-tests --test golden_sparse bge_m3:: -- --test-threads=1`
/// (and the same shape with `bge_m3_f16::`/`bge_m3_bf16::`) pass on the processor. On the accelerator, each
/// module was actually run per process this time rather than assumed from the whole-file figures above —
/// `CANDDING_TEST_DEVICE=auto cargo test -p candding --features metal,model-tests --test golden_sparse <module>
/// -- --test-threads=1`: `bge_m3::` (5 passed; 0 failed, 12.66s), `bge_m3_f16::` (3 passed; 0 failed, 8.98s) and
/// `bge_m3_bf16::` (3 passed; 0 failed, 10.76s) — all three compute for real on both devices exactly as the
/// figures above already measured, `bge_m3_f16` included (it refuses only on the processor, by this entry's own
/// `accel_only_dtypes`, not on Metal), unmoved.
///
/// Re-verified on 2026-09-23 after the tokenizer-path fix above (the same three commands, this entry's own three
/// modules): `bge_m3::` 5/5 on the processor (1303.28s — a real F32 forward pass over all nine fixtures, `long`
/// included, on a shared machine) and 5/5 on the accelerator (20.12s); `bge_m3_f16::` 3/3 on the processor
/// (0.00s, the refusal path, unchanged) and 3/3 on the accelerator (13.35s, a real forward pass); `bge_m3_bf16::`
/// 3/3 on the processor (0.00s, refusal) and 3/3 on the accelerator (19.88s, real). This is the first time row 4
/// (`whitespace`) was ever compared numerically under the F16 and BF16 accelerator ceilings rather than
/// intercepted by the stale-divergence branch before reaching them, and it clears both. Before removing
/// `expected_divergence`, the same processor `bge_m3::` command was run once more with the regenerated fixture
/// but the stale entry still in place, to confirm the guard `assert_sparse_row`'s own doc promises actually
/// fires rather than only reading as though it would: it failed loudly on all three content tests, each one
/// naming row 4 and reporting "candding now returns 1 nnz (recorded 1), the reference 1 nnz (recorded 0)" —
/// exactly the staleness `ExpectedDivergence`'s own doc describes, not a different failure.
pub(super) const BGE_M3_SPARSE: SparseEntry = SparseEntry {
  id: "BAAI/bge-m3",
  family: Some(Family::XlmRoberta),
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
  head_source: None,
  head_revision: None,
  computation: SparseComputation::Encoded,
};
