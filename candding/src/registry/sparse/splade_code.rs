use crate::models::SparseHead;
use crate::registry::DtypeSupport;
use crate::registry::Family;
use crate::registry::Support;
use crate::registry::WeightsFormat;
use crate::registry::sparse::entry::SparseComputation;
use crate::registry::sparse::entry::SparseEntry;

/// `naver/splade-code-06B`'s published weight file holds 310 tensors, every one an ordinary Qwen3 backbone
/// tensor (`model.embed_tokens.weight`, 28 layers' worth of attention/MLP/norm weights, `model.norm.weight`) —
/// a search across all of them for a transform, a decoder or any bias matches nothing, and `lm_head.weight is
/// embed_tokens.weight: True` at runtime. **The head owns zero parameters**: `SparseHead::SpladeTied` decodes
/// straight off the backbone's own tied embedding table (`models::sparse::splade_tied`'s own doc explains the
/// tie), unlike `SpladeMlm`'s BERT head, which owns a transform and a decoder bias this checkpoint has no
/// tensors for at all. What is new is the encoder: `config.json` declares `"is_causal": false`, which
/// `Qwen3Config`/`Qwen3Model` (Phase 3b Part 3a, commit `751d97e`) read into a bidirectional branch built from
/// `AttentionMask::padding`, the same constructor every other bidirectional family already uses.
///
/// `default_max_length` is 1024, not the checkpoint's own declared `max_position_embeddings` of 40 960. The
/// reference's own SPLADE pooling never chunks (`utils.py`'s `splade_max` runs `log(1+relu(·))` on the whole
/// `(batch, seq, vocab)` logits tensor at once): at 40 960 and this pipeline's own default batch of 8, that
/// tensor is `8 × 40960 × 151936 × 4 = 199,145,553,920` bytes (185.47 GiB), impossible on any machine this
/// catalog runs on. candding's own head chunks (`splade_tied::CHUNK`) and never builds that tensor regardless of
/// length, but the registry's declared maximum is a promise about what a caller — or a future reference rerun —
/// can safely reach for, not only about what this one chunked implementation happens to survive today. 1024
/// keeps that same formula, `8 × 1024 × 151936 × 4 = 4,978,638,848` bytes (4.64 GiB), comfortably inside this
/// project's 36 GiB machine with the "one heavy job at a time" rule this catalog already runs under, 40× smaller
/// than the checkpoint's own ceiling and small enough that even an unchunked reproduction of the reference stays
/// survivable. It is also large enough that the `long` fixture (939 tokens, measured below) is never truncated,
/// so its own token count compares against the reference exactly rather than at whatever the cap floors it to.
///
/// **The empty-input gate.** This checkpoint's tokenizer inserts no beginning or end token at all
/// (`tokenizer.json`'s `post_processor` is bare `ByteLevel`, no `TemplateProcessing`), so the empty string
/// tokenizes to **zero** ids — every other sparse entry's tokenizer emits at least one. The reference itself
/// crashes encoding that fixture alone (`RuntimeError: cannot reshape tensor of 0 elements into shape [1, 0,
/// -1, 128]`). Three checks exist for this shape, though the shipping pipeline reaches only one of them:
///
/// - `models::sparse::splade_tied::SpladeTiedSparse::forward` and `pool_logits` each refuse a zero-length
///   sequence on their own terms before any tensor op runs, mutation-tested in
///   `models::sparse::splade_tied::tests::empty` — candle hits the identical reshape ambiguity PyTorch does,
///   measured directly by mutating the guard away: `Candle(cannot reshape tensor of 0 elements to (1, 0, ()))`.
///   Both are unreachable from `SparseTextEmbedding::embed` once the chunk-level check below exists — it
///   catches every all-empty chunk first — so in the shipping pipeline these two are backstops, not a second
///   independent line of defense; they stay reachable for a caller that reaches `SparseModel::forward` or
///   `pool_logits` directly, exactly what `tests::empty` does.
///   A row that is zero-length only *within* an otherwise real batch is a second, different case: `AttentionMask::padding`
///   floors every one of that row's keys, and candle's Metal SDPA kernel divides a zero softmax sum for a query
///   row with no visible key and returns `NaN` for it (`.claude/skills/device-compat/SKILL.md`'s own documented
///   reason `AttentionMask::sliding` keeps an own-key exemption and `padding` does not, because no bidirectional
///   family before this checkpoint could ever reach a fully-masked row to need one). `forward_with_empty_rows`
///   gathers the real rows into their own contiguous batch, encodes and pools only those, and splices the
///   zero-length rows back in as empty `SparseEmbedding`s without ever handing one to the encoder — proven on
///   real Metal hardware by `tests::empty::a_zero_length_row_among_real_rows_does_not_corrupt_the_real_row_on_metal`,
///   not only on the CPU path that never needed it before.
/// - A **third** case surfaces one level up, in the pipeline every sparse model shares: `embed::sparse`'s
///   `embed_chunk` calls `TextTokenizer::encode`, which builds its `(batch, seq)` tensors with `Tensor::from_vec`
///   directly on the caller's device. A **whole chunk** that is empty — every text in it zero tokens — makes
///   that call's own tensor zero-sized, and candle's Metal backend refuses to allocate a zero-byte buffer at
///   all: measured directly, independent of this model, memory pressure or anything else, as `Metal error
///   Failed to create metal resource: Buffer` from `Tensor::from_vec(Vec::<u32>::new(), (1, 0), &metal_device)`
///   alone. `sorted_indices`' own longest-first grouping is exactly what turns this from a theoretical shape
///   into a real one: batching this catalog's own nine fixtures at this pipeline's default batch size of 8
///   puts the lone `empty` fixture by itself in a trailing chunk of one, which is a whole-chunk-empty case on
///   Metal even though no *individual* model ever sees a mixed batch mishandle it. `embed_chunk` now checks
///   `self.tokenizer.count(texts)` — CPU-only, no tensor, no device — before ever calling `encode`, and returns
///   empty rows directly for an all-empty chunk; mutation-tested in `embed::sparse::tests`
///   (`an_all_empty_chunk_never_reaches_the_model`, and `a_mixed_chunk_still_reaches_the_model` proving a chunk
///   with even one real row is untouched by the new guard). This fix lives in the shared pipeline because the
///   hazard is triggered by chunking, not by anything model-specific, but it is inert for every other catalog
///   entry: no other sparse tokenizer ever returns a zero count, so `sparse_dtype_runs_on`'s own two existing
///   entries take the exact code path they always did. This is the one check `SparseTextEmbedding::embed`
///   actually reaches for every all-empty input this checkpoint's own tokenizer can produce, `forward`'s and
///   `pool_logits`'s own checks above included.
///
/// The generated `sparse.safetensors` represents the empty row the same way the reference does when its own
/// tokenizer gives it at least one padded position to compute with: a genuine, all-zero sparse vector (0 of
/// 151 936 columns), not an omitted row — see `scripts/gen_reference.py`'s `encode_sparse_splade_tied_rows`
/// for how it is rescued into existence (paired with a companion text in an explicit two-wide batch, since
/// `SPARSE_BATCH_SIZE`'s own default of 1 still encodes the pair one at a time and reproduces the reference's
/// crash) without changing how any other fixture, or either existing sparse entry, is generated.
///
/// **The batch-tolerance gate.** At the checkpoint's native BF16, the reference's own alone-encoded and
/// 9-fixture-batched outputs differ by 0.20458984375 at worst (`multilingual`, vocabulary id 100 665) — a
/// half-precision artifact of the reference's own kernel dispatch
/// (`.superpowers/sdd/phase-3b-batch-noise.md`: padding forces a different, mask-carrying attention path than
/// an unpadded call takes, and finer precision rarely produces the near-ties coarser bf16 does at the pooling
/// arg-max), not a padding or masking defect either side's code carries: an equal-length batch (no padding at
/// all) differs by exactly 0.0, and swapping a padded region's entire content changes real-token logits by
/// exactly 0.0 too. Measured myself at full precision — the regime candding actually computes in, since BF16
/// has no CPU matmul in candle and is refused there outright — the same 9-fixture alone-vs-batched comparison,
/// all-F32, `uv run --project scripts <ad hoc script over the cached checkpoint, SparseEncoder,
/// model_kwargs={"dtype": torch.float32}, device="cpu">` collapses to **1.335591e-4** (still `multilingual`, a
/// different vocabulary id, 5639) — about 1500× smaller than the bf16 figure. This is the number the entry
/// records, not the 0.2046 figure and not the existing dense `Tolerance::F32_CPU.single_vs_batch` constant of
/// 1e-5, which was never measured against this checkpoint's own dynamics.
///
/// candding's own right-padding convention does not reproduce this at all — measured, not assumed. The
/// dedicated golden test (`golden_sparse.rs`'s `splade_code_batch_tolerance` module) compares candding's own
/// alone-encoded output against its own 8-wide batched output (the `empty` fixture excluded, matching the
/// batch-noise investigation's own methodology) at a ceiling of 2e-4 — set with headroom above the reference's
/// own 1.335591e-4 full-precision figure, not against candding's own noise floor, which turned out far tighter:
/// **1.6376e-5 worst case on CPU** (`whitespace`, 526.85s), **exactly 0.0 on Metal** on every one of the eight
/// fixtures. This is Part 3's own answer to the one question the batch-noise investigation left open: candding
/// does not inherit the reference's own left-padding-and-kernel-dispatch sensitivity, confirmed independently by
/// `models::sparse::splade_tied::tests::empty::a_zero_length_row_among_real_rows_matches_the_row_encoded_alone`
/// and by `qwen3::model::tests::bidirectional::bidirectional_branch_excludes_padded_positions`: a real token's
/// absolute position is the same whether or not trailing padding follows it, so RoPE's relative-offset-only
/// attention never sees the shift the reference's left-padding convention forces on it.
///
/// The licence is not the Creative Commons text its own repository tag (`cc-by-nc-sa-4.0`) names: the bundled
/// `Splade-Code LICENSE.txt` is NAVER's own numbered "Non-Commercial License", non-exclusive and
/// non-sublicensable, and its fourth clause is a contribution grant-back — "if you contribute to the project...
/// you agree to grant... NAVER... a non-exclusive, perpetual, irrevocable, royalty-free... license... for any
/// purpose" — a term the standard CC BY-NC-SA 4.0 legal code does not impose at all. Either way it is
/// non-commercial, which keeps it out of `.github/workflows/ci.yml` and `metal.yml` exactly as the roadmap's own
/// jina-embeddings-v3, jina-colbert-v2 and jina-reranker-v2-base-multilingual entries are documented to stay
/// (`website/content/docs/roadmap.mdx`) — a promise this file's own comment made before any of those three had
/// landed in this registry as code, and `registry::multi_vector::JINA_COLBERT_V2_MULTI_VECTOR` (Phase 4b Part 2)
/// is the first to keep it: the same non-commercial exclusion, applied the first time a real entry existed to
/// apply it to rather than only stated in advance. `justfile`'s `test-models`/`test-metal` recipes still reach
/// both entries, the same as `BAAI/bge-m3`'s own sparse entry, which is excluded from the same two workflow files
/// for its size rather than its licence. Now mechanically enforced rather than only hand-kept:
/// `candding/tests/workflow_license_exclusion.rs` reads every file under `.github/workflows/`, comment lines aside,
/// against `descriptor.license` for every registered entry, this one included, and fails if a non-commercial id is
/// ever named in one (`.superpowers/sdd/phase-4b-review.md`, M5; `phase-5c-review.md`, M2).
///
/// Verified on 2026-09-17, against this exact commit: `cargo test -p candding --features model-tests --test
/// golden_sparse -- --test-threads=1` and `CANDDING_TEST_DEVICE=auto cargo test -p candding --features
/// metal,model-tests --test golden_sparse -- --test-threads=1` — both pasteable as written, both pass the whole
/// file (all three registered sparse entries plus `support::`'s own unit tests) in full: 44/44 on CPU in
/// 2160.73s, 44/44 on Metal in 72.59s.
///
/// That 44/44 is not 44 real forward passes for this entry alone, the same disclosure bge-m3's own entry above
/// makes for its column: on both devices, only `splade_code` (F32) and `splade_code_batch_tolerance` compute
/// anything. `splade_code_f16` and `splade_code_bf16` take the refusal path on *both* CPU and Metal, not only
/// CPU — because `dtypes.f16`/`dtypes.bf16` are `Unsupported` above with `accel_only_dtypes` left empty,
/// `sparse_dtype_runs_on`'s registry check (`tests/support/sparse/mod.rs`) is not gated by device the way the
/// CPU-only accelerator check is, so it refuses F16 identically on Metal, unlike bge-m3's own F16, which is
/// `Verified` and accelerator-only and so does compute there. BF16 on CPU is refused earlier still, by
/// `embed::builder::resolve_dtype`'s own unconditional `device.is_cpu()` branch, before this entry's own
/// `DtypeSupport` is even read — candle has no CPU BF16 matmul at all, a hard, model-agnostic rule bge-m3's own
/// entry names for the same reason, not a fact this entry's own `Unsupported` declares. Only BF16 on Metal is
/// this entry's own registry choice rather than a categorical device rule: Metal computes BF16 fine (bge-m3's
/// own BF16 clears there), this checkpoint's own BF16 output on Metal just misses the column, below.
///
/// F32 clears all eight non-empty fixtures on both devices, for real, through the two commands above: worst
/// max-abs 3.8669e-5 on CPU (`long`), 3.6895e-5 on Metal (`multilingual`), both against a 1e-4 ceiling, Jaccard
/// 1.0 and cosine ≥0.99999958 throughout; the `empty` fixture compares as two empty vectors on both sides.
///
/// F16 and BF16 are `Unsupported`, not loosened. Both were measured once with a real forward pass, before this
/// status existed, by building the model directly and bypassing `reject_unsupported_sparse_dtype` on purpose —
/// not through the golden suite's own dtype modules, which is exactly why that measurement has to be recorded
/// here rather than left for `splade_code_f16`/`splade_code_bf16` to re-derive on a run that no longer computes
/// them at all: CPU's F16 run missed at its first-checked fixture, `short`, max-abs 1.17e-1 against a 5e-3
/// ceiling (Jaccard 0.9678, cosine 0.999495); Metal's F16 run missed the same fixture at max-abs 9.4756e-3
/// (Jaccard 0.994453, cosine 0.99999410) and its BF16 run at max-abs 7.0844e-2 against a 5e-2 ceiling (Jaccard
/// 0.972623, cosine 0.99963218) — both closer than the CPU F16 miss but still over, so `accel_only_dtypes`
/// stays empty, the same shape SPLADE_PP_en_v1's own entry has rather than bge-m3's.
///
/// **The two commands quoted above no longer describe how this suite runs.** Phase 3c Part 4 added a fourth
/// entry (`registry::sparse::MINICOIL_V1`) to this same file, and a whole-file processor run — the exact `cargo
/// test -p candding --features model-tests --test golden_sparse -- --test-threads=1` quoted above — was killed
/// twice by the memory guard on the same machine, both times at this entry's own module boundary: every
/// `golden_sparse!`/`golden_sparse_dtype!` module caches its own loaded model in a `OnceLock` that lives for the
/// whole process, so residency accumulates through the file rather than releasing between models, and by the
/// time this entry's own 1.19 GB load is reached, `bge_m3`'s three dtype copies and `splade`'s are already
/// resident and never freed. `justfile`'s `test-models`/`test-metal` now loop one module per process instead
/// (`SPARSE_MODULES`'s own comment there names why), the same shape `test-qwen3-large` already used for the two
/// large Qwen3 models. There is no longer a single whole-file transcript for this catalog to quote; this entry's
/// own four modules are re-verified against that split, on 2026-09-17, each its own process: `cargo test -p
/// candding --features model-tests --test golden_sparse splade_code:: -- --test-threads=1` (644.88s, 5/5, the
/// same F32 figures above), `splade_code_f16::` (0.00s, 3/3, still the refusal path), `splade_code_bf16::`
/// (0.00s, 3/3, still refused), `splade_code_batch_tolerance::` (152.99s, 1/1) — all on the processor. The same
/// four modules were then actually run per process on the accelerator too, rather than assumed from an earlier
/// whole-file number — `CANDDING_TEST_DEVICE=auto cargo test -p candding --features metal,model-tests --test
/// golden_sparse <module> -- --test-threads=1`: `splade_code::` (16.62s, 5/5, computing for real),
/// `splade_code_f16::` (12.10s, 3/3, still refusing — neither F16 nor BF16 carries an accelerator-only
/// exception), `splade_code_bf16::` (3.55s, 3/3, still refusing) and `splade_code_batch_tolerance::` (6.91s,
/// 1/1).
pub(super) const NAVER_SPLADE_CODE_06B: SparseEntry = SparseEntry {
  id: "naver/splade-code-06B",
  family: Some(Family::Qwen3),
  head: SparseHead::SpladeTied,
  vocab_size: 151936,
  default_max_length: 1024,
  cpu: Support::Verified,
  metal: Support::Verified,
  cuda: Support::Untested,
  dtypes: DtypeSupport {
    f32: Support::Verified,
    f16: Support::Unsupported,
    bf16: Support::Unsupported,
  },
  license: "NAVER Non-Commercial (Splade-Code)",
  size_gb: 1.19,
  phase: 3,
  weights: WeightsFormat::Safetensors,
  gated: false,
  accel_only_dtypes: &[],
  head_source: None,
  head_revision: None,
  computation: SparseComputation::Encoded,
};
