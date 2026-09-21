use crate::models::MultiVectorHead;
use crate::multi_vector::MaskedRowFill;
use crate::multi_vector::ScoreReduction;
use crate::registry::DtypeSupport;
use crate::registry::Family;
use crate::registry::Support;
use crate::registry::WeightsFormat;
use crate::registry::multi_vector::entry::MultiVectorEntry;

/// A third row for `BAAI/bge-m3`'s repository id, beside the untouched dense entry in `xlm_roberta.rs` and the
/// sparse one in `registry::sparse::bge_m3`: one set of encoder weights, three independently statused catalog
/// entries, the shape this repository actually has. The head is `colbert_linear.pt` (2 100 674 bytes,
/// `Linear(1024, 1024)` with bias, published as float16), loaded the way `models::multi_vector::m3_colbert`
/// documents; `default_max_length` matches the dense and sparse entries' own 8192.
///
/// `keeps_cls_row: false` — measured live, `.superpowers/sdd/phase-4-facts.md` §5.2: `_colbert_embedding`'s own
/// `last_hidden_state[:, 1:]` drops the classification row before the projection ever runs, and the reference's
/// own `_process_colbert_vecs` then trims to `tokens_num - 1` real rows. An input that tokenizes to nothing but
/// `<s></s>` (the `empty` fixture) still yields exactly one row, not zero — the end token survives even though
/// the classification token does not. Both Stanford-ColBERT-style checkpoints Part 3 adds later keep the row this
/// one drops; see that field's own doc on `MultiVectorEntry` for why this has to be data a checkpoint states
/// rather than a rule either family or head branches on.
///
/// `score_reduction: ScoreReduction::MeanByQueryLength` — measured from the installed `FlagEmbedding`'s own
/// `colbert_score`, `.superpowers/sdd/phase-4-facts.md` §5.3: `scores = torch.sum(scores) / q_reps.size(0)`,
/// dividing by the real query length rather than reporting the plain MaxSim sum. `sentence-transformers`' own
/// `maxsim`, the reference the two later ColBERT checkpoints are scored through, defaults to the unscaled sum
/// instead — the second divergence this milestone's own brief names, carried the same way as `keeps_cls_row`.
///
/// `masked_document_row_fill: MaskedRowFill::Zero` — measured from the installed `FlagEmbedding`'s own
/// `_colbert_embedding`, `finetune/embedder/encoder_only/m3/modeling.py:159-171`: `colbert_vecs *
/// mask[:, 1:][:, :, None]`, zeroing a masked row by multiplying it against the attention mask rather than
/// filling it with the dtype minimum. `sentence-transformers`'s own `maxsim`, the reference the two later
/// ColBERT checkpoints are scored through, fills with the dtype minimum instead and says so in its own source
/// comment (`MaskedRowFill`'s own doc) — the third divergence this catalog's own brief names, carried the same
/// way as `keeps_cls_row`/`score_reduction`. Unreachable today, the identical reason those two were before this
/// catalog's first golden fixture existed: `multi_vector::late_interaction_score_for` takes no document mask
/// (its own doc), so no comparison this crate runs ever reaches a masked row to fill either way.
///
/// `whitespace` (`"   \n\t  "`) is a documented, expected disagreement here too, the identical root cause
/// `registry::sparse::BGE_M3_SPARSE`'s own doc names for its sparse sibling: the published `tokenizer.json`
/// candding replays gives it three ids where the reference's own `AutoTokenizer` gives two, so the two sides'
/// row counts disagree by one (two rows against one) for a structural reason no numeric tolerance closes. Carried
/// as fixture data (`multi_vector_meta.json`'s own `expected_row_count_divergence`), and *required* rather than
/// excluded everywhere it is reached: `raw`/`query`/`passage_matches_reference` assert the exact recorded row
/// counts on row 4 instead of comparing it at all, and the golden suite's own `late_interaction_scores_match_the_
/// reference` visits every one of the `9 × 9` score pairs rather than skipping the 17 that touch row 4 — 64 of the
/// 81 get the ordinary numeric agreement assertion, and the other 17 assert the same recorded row-count fact
/// directly (not a claim about the score itself, which two real measured pairs proved is not reliably one-sided:
/// query `multilingual` against document `whitespace` disagreed by 2.5386e-3 against a 1e-3 ceiling, but query
/// `short` against the identical document disagreed by only 3.8549e-4, comfortably under it). Every one of the 81
/// pairs carries a real, falsifiable assertion; none is silently unchecked.
///
/// Verified on 2026-09-20 against this exact commit. F32: `cargo test -p candding --features model-tests --test
/// golden_multi_vector bge_m3:: -- --test-threads=1` (6/6, 654.89s) and `CANDDING_TEST_DEVICE=auto cargo test -p
/// candding --features metal,model-tests --test golden_multi_vector bge_m3:: -- --test-threads=1` (6/6, 36.45s) —
/// every fixture's rows, the full score matrix and determinism all measured for real on both devices.
///
/// F16 is `Unsupported`, on both devices, measured rather than assumed accelerator-only the way the sparse
/// sibling's own F16 is. Measured before this entry's own dtype flipped to `Unsupported` — the figures below are
/// pre-flip: `multi_vector_dtype_runs_on` now returns `false` for this combination, so re-running the same
/// command today reports 4 passed with no forward pass at all rather than reproducing them. `... --test
/// golden_multi_vector bge_m3_f16:: -- --test-threads=1` gave 1 passed (the score cross-check) and 3 failed on
/// the processor (`passage`/`query`/`raw_matches_reference`, all three at the `long` fixture's row 11: cosine
/// 0.996413 against a 0.998 floor, max-abs 8.73e-3 against 5e-2 — the floor is what missed, not the ceiling); the
/// identical shape on Metal, same command with `metal,model-tests` and `CANDDING_TEST_DEVICE=auto`, missed at
/// row 43 instead: cosine 0.995938, max-abs 1.06e-2 — a narrower cosine margin than the processor's own, not a
/// wider one. The accelerator did not rescue this format the way it does for `registry::sparse::BGE_M3_SPARSE`'s
/// own F16 on the same checkpoint: that entry clears Metal at cosine ≥0.999999 and only misses the processor;
/// this head's own numbers missed both, so this is `Unsupported` everywhere rather than `accel_only_dtypes`, a
/// different resolution from its sibling's for the same reason `naver/splade-code-06B`'s own F16
/// (`registry::sparse`'s own doc) stays `Unsupported` everywhere instead of following bge-m3 sparse's split.
///
/// BF16 is `Unsupported` too, measured rather than assumed `Verified`-on-Metal the way most of this catalog's
/// entries are: the same command with `bge_m3_bf16::` misses on Metal at cosine 0.993908 against a 0.995 floor,
/// max-abs 1.15e-2 — narrower than F16's own margin on the same device, not wider. BF16 on the processor is not a
/// second, independent miss to report: `candle` has no CPU BF16 matmul for any model, so `resolve_dtype` refuses
/// it unconditionally before any forward pass runs, the same refusal every catalog entry gets regardless of what
/// its own `dtypes.bf16` says.
///
/// `late_interaction_scores_match_the_reference` is the one test that would pass on every dtype and both devices,
/// including F16 and BF16 where the row-content tests miss, on a checkpoint whose half-precision forward pass
/// actually runs — read directly from `models::multi_vector::m3_colbert` rather than assumed: `project_rows`
/// calls `l2_normalize_rows` on every row before any trimming happens, so every row this head returns is unit
/// length. A half-precision row's own per-component error survives in full in a raw row-to-row comparison (which
/// is what `passage`/`query`/`raw_matches_reference` run), but the same error, applied to a dot product of two
/// unit vectors, is bounded by the vectors' own angular deviation rather than by their magnitude — and
/// `ScoreReduction::MeanByQueryLength` divides the summed error back down by the query's own row count on top of
/// that. Both act to keep the score-level deviation far under `score_max_abs`'s own ceiling even where the
/// row-level cosine floor already misses. Unlike the row-level misses above, this checkpoint's own score-level
/// deviation was never independently re-measured to an exact figure and cannot be: `f16`/`bf16` are `Unsupported`
/// here on both devices, so no forward pass in either format ever runs for this entry to measure.
/// `MultiVectorTolerance`'s own `HALF`/`BF16` `score_max_abs` columns are measured now regardless — from every
/// F16/BF16 module that does compute for real across the other three catalog entries (`MultiVectorTolerance`'s
/// own doc names the seven figures), not from this one, which has none to contribute.
/// chosen before any half-precision run existed, not a tightened, freshly measured ceiling.
pub(super) const BGE_M3_MULTI_VECTOR: MultiVectorEntry = MultiVectorEntry {
  id: "BAAI/bge-m3",
  family: Family::XlmRoberta,
  head: MultiVectorHead::M3Colbert,
  default_max_length: 8192,
  keeps_cls_row: false,
  projection_in: 1024,
  projection_out: 1024,
  projection_bias: true,
  normalize: true,
  score_reduction: ScoreReduction::MeanByQueryLength,
  query_marker: None,
  document_marker: None,
  query_length: None,
  attends_to_mask_tokens: false,
  masked_document_row_fill: MaskedRowFill::Zero,
  cpu: Support::Verified,
  metal: Support::Verified,
  cuda: Support::Untested,
  dtypes: DtypeSupport {
    f32: Support::Verified,
    f16: Support::Unsupported,
    bf16: Support::Unsupported,
  },
  license: "MIT",
  size_gb: 2.27,
  phase: 4,
  weights: WeightsFormat::Pickle,
  gated: false,
  accel_only_dtypes: &[],
};
