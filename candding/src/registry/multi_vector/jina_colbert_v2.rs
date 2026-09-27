use crate::models::MultiVectorHead;
use crate::models::xlm_roberta_flash::PositionScheme;
use crate::multi_vector::MaskedRowFill;
use crate::multi_vector::ScoreReduction;
use crate::registry::DtypeSupport;
use crate::registry::Family;
use crate::registry::Support;
use crate::registry::WeightsFormat;
use crate::registry::multi_vector::entry::MultiVectorEntry;

/// Closes Phase 4. `jinaai/jina-colbert-v2`'s own readme calls it a ColBERT-style model built on the ALiBi
/// JinaBERT family candding already ships; measurement (`.superpowers/sdd/phase-4-facts.md` §3, Phase 4b Part 1)
/// says that is false — fused query/key/value projections, rotary positions with no learned table and post-norm
/// blocks over XLM-RoBERTa-large's own 24-layer, 1024-hidden shape, a new family (`Family::XlmRobertaFlash`)
/// rather than a new head on an existing one. The head itself is the part that is not new: a bias-free
/// `linear.weight (128, 1024)` at the root of the same `model.safetensors` its encoder reads, the identical shape
/// `MultiVectorHead::StanfordColbert` already runs twice — `MultiVectorHead::JinaColbert` reuses that shape of
/// projection over the new encoder rather than inventing a second one.
///
/// **How this checkpoint is identified.** Its `config.json` carries no `model_type` field at all — confirmed
/// directly (`models::xlm_roberta_flash::config`'s own test transcribes the published file byte for byte) — so
/// neither `Family::from_model_type` nor `models::load_encoder`'s string-keyed dispatch has, or gets, an entry
/// for it; inventing a key nothing in the file publishes would be exactly the silent-wrong-family risk a missing
/// key is supposed to prevent, not a way around it. This checkpoint is identified the same way every catalog
/// entry already is: by its registry id string alone. `family: Family::XlmRobertaFlash` and `head:
/// MultiVectorHead::JinaColbert` below are compile-time constants on this one entry, never read back out of a
/// fetched file, and `models::load_multi_vector`'s own `JinaColbert` arm parses `config_json` straight into
/// `XlmRobertaFlashConfig` and calls `XlmRobertaFlashModel::load` directly — bypassing `models::load_encoder`'s
/// dispatch table entirely, the same way `SparseHead::Bm42`/`MiniCoil` already bypass it for a concrete type that
/// dispatch cannot return. A future checkpoint cannot collide with this one's own key because there is no shared
/// key space to collide in: the one dispatch point is this entry's own id, and everything downstream is either a
/// constant on it or a runtime check — `XlmRobertaFlashModel::load` refuses any config whose
/// `position_embedding_type` is not this entry's `position_scheme`, `rotary`, and every `VarBuilder::get` this head's
/// own `load` and its encoder's own `load` make (including the projection checked against `projection_in`/
/// `projection_out` below) fails loudly on a real tensor shape that disagrees with what this entry declares.
///
/// **The fourth convention.** `.superpowers/sdd/phase-4-facts.md` §3.2: `attend_to_mask_tokens: true` in this
/// checkpoint's own `artifact.metadata`, where both `StanfordColbert` checkpoints publish `false`. Its own
/// self-attention *can* see the `[MASK]`-expansion positions a padded query carries past its real content; both
/// siblings' cannot. Carried as `attends_to_mask_tokens` below, read by `models::multi_vector::jina_colbert::
/// JinaColbert::forward_query` alone, with its own test that fails when the field is ignored
/// (`models::multi_vector::jina_colbert::tests::mask_attendance`) — the discipline `.superpowers/sdd/
/// phase-4a-review.md`'s own finding (I1) already forced onto `keeps_cls_row`/`normalize`/`projection_bias`, not
/// repeated as a hardcoded head-wide behaviour this milestone would have reintroduced the identical defect with.
///
/// **Four facts measured rather than re-derived.** `query_length: Some(32)`, a third independent confirmation of
/// the same number from a different encoder family (`.superpowers/sdd/phase-4-facts.md` §3.2, alongside §1.2's
/// and §2.2's own). `default_max_length: 300`, `doc_maxlen` — a truncation cap for documents, not a padding
/// target, the identical number and the identical shape `answerdotai/answerai-colbert-small-v1`'s own entry
/// already carries. Punctuation dropped from the document side (`mask_punctuation: true`), the same skiplist
/// mechanism both `StanfordColbert` checkpoints already run. The licence, `cc-by-nc-4.0`, non-commercial — the
/// only one among this phase's checkpoints. Neither `.github/workflows/ci.yml` nor `metal.yml` runs any
/// multi-vector golden test for any entry today, commercial or not, so the licence is not the reason this one is
/// currently absent from either file; what it does mean is that this entry must **never** be added to either, or
/// to any other workflow — `tests/workflow_license_exclusion.rs` (repository root `candding/tests/`) enforces that
/// mechanically now, reading every file under `.github/workflows/`, comment lines aside, against
/// `descriptor.license` for every registered entry rather than only this one (`.superpowers/sdd/phase-4b-review.md`,
/// M5; `phase-5c-review.md`, M2). `justfile`'s `test-models`/`test-metal` recipes still reach it,
/// the same as `registry::sparse::NAVER_SPLADE_CODE_06B` and as `BAAI/bge-m3`'s own sparse entry (excluded from
/// the same two workflow files for size rather than licence).
///
/// **What is inferred rather than independently re-measured, and how the inference was then checked.**
/// `keeps_cls_row: true`, `score_reduction: ScoreReduction::Sum` and `masked_document_row_fill:
/// MaskedRowFill::DtypeMinimum` are not among the four facts above; they are read here from architectural
/// identity: this checkpoint's own `config.json` declares `"architectures": ["HF_ColBERT"]`, the identical tag
/// and the identical generic `sentence-transformers` `MultiVectorEncoder`/`Dense`/`Normalize`/`MultiVectorMask`
/// pipeline both `StanfordColbert` checkpoints load through (`.superpowers/sdd/phase-4-facts.md` §3.4: "Same
/// MaxSim formula as §1.4... with the one measured per-checkpoint difference already stated in §3.2" — naming
/// `attend_to_mask_tokens` as the *only* scoring-adjacent divergence this survey found for this checkpoint, which
/// is exactly why the masked-row fill is inferred rather than independently re-measured here too). The reference this entry's own golden fixture is generated from
/// (`scripts/gen_reference.py`'s `run_stanford_colbert`, extended to accept `--trust-remote-code`/
/// `--code-revision` and to read `attend_to_mask_tokens` from this checkpoint's own `artifact.metadata`) runs the
/// identical hand-applied Stanford-shaped computation as the other two entries, not a second, independently
/// written reference. `keeps_cls_row` is corroborated independently anyway, the same row-count method
/// `.superpowers/sdd/phase-4-facts.md` §2.2 used for `answerdotai/answerai-colbert-small-v1`: the `empty` and
/// `whitespace` fixtures both tokenize, with the document marker prepended, to exactly three positions
/// (`<s> [DocumentMarker] </s>`), and the generated `multi_vector.safetensors`'s own `raw_offsets` gives both
/// exactly three rows, not two — the row count "keep CLS" predicts, not "drop CLS."
///
/// **A real bug this port's own golden run found, not a pre-existing one.** The query path missed its own
/// reference badly on the first real run (cosine 0.90, not garbage but not close) — `embed::multi_vector::build::
/// build_query_tokenizer` filled every query's `[MASK]`-expansion padding positions with the literal token
/// `"[MASK]"`, hardcoded crate-wide, and this checkpoint's own SentencePiece vocabulary has no such token: its
/// mask token is `<mask>` (`tokenizer_config.json`'s own `mask_token` key), so the unresolved literal silently
/// fell back to id 0 — this checkpoint's own `<s>` — filling every padding position with the wrong embedding
/// entirely. Fixed by `crate::tokenizer::read_mask_token`, which resolves the real name from the checkpoint's own
/// `tokenizer_config.json` instead of assuming the BERT-family literal every checkpoint registered before this
/// one happens to use; both `StanfordColbert` checkpoints are unaffected, since neither one's own file names a
/// `mask_token` different from that same fallback literal. A second, unrelated fixture-generation bug surfaced
/// alongside it: this checkpoint's own published `tokenizer.json` embeds `"truncation": {"max_length": 300,
/// ...}`, which a bare `Tokenizer::from_file` installs the same way `tokenizer.rs`'s own doc already documents
/// for an embedded *padding* config, so the reference generator's own tokenizer-agreement check compared an
/// untruncated `AutoTokenizer` call against a silently-truncated-to-300 published-file replay on the `long`
/// fixture; fixed with `published.no_truncation()` before the comparison, in `scripts/gen_reference.py`'s
/// `assert_transformers_tokenizer_matches_the_published_file`.
///
/// Weights `1 119 027 888` bytes (`model.safetensors`, bfloat16, confirmed by range request against the header,
/// `.superpowers/sdd/phase-4-facts.md` §3.1/§3.3) — `size_gb: 1.12`. The published `onnx/model.onnx_data` export
/// is not fetched (`hub::INCLUDE_PATTERNS` has no `*.onnx` pattern and none is added for this entry): candding
/// does not read that format, and safetensors is the only file this port needs.
///
/// Verified on 2026-09-21 against this exact commit, every dtype passing its golden suite on both devices, a
/// cleaner outcome than `BAAI/bge-m3`'s own head (which misses F16/BF16 everywhere) and matching both
/// `StanfordColbert` entries' own clean sweep: `cargo test -p candding --features model-tests --test
/// golden_multi_vector jina_colbert_v2:: -- --test-threads=1` (F32, 6/6, 547.29s), `CANDDING_TEST_DEVICE=auto
/// cargo test -p candding --features metal,model-tests --test golden_multi_vector jina_colbert_v2:: --
/// --test-threads=1` (F32, 6/6, 6.18s), the same two commands with `jina_colbert_v2_f16` (4/4, 109.35s CPU / 3.15s
/// Metal, a real forward pass on both devices — this checkpoint's own F16 does not need `accel_only_dtypes` the
/// way several other catalog entries' half-precision runs do) and `jina_colbert_v2_bf16` (4/4, 0.00s CPU — refused
/// unconditionally by `resolve_dtype`, no forward pass, the same refusal every catalog entry gets; 4/4, 2.89s
/// Metal — a real one). Six modules across both devices (three dtypes each on CPU and Metal), twenty-eight test
/// executions in total: five modules compute for real, twenty-four of those executions among them, and one
/// (BF16 on CPU) takes the refusal path, the other four. Every module that computes for real recomputes
/// `late_interaction_scores_match_the_reference`'s own end-to-end score cross-check as well as the three
/// row-content comparisons.
pub(super) const JINA_COLBERT_V2_MULTI_VECTOR: MultiVectorEntry = MultiVectorEntry {
  id: "jinaai/jina-colbert-v2",
  family: Family::XlmRobertaFlash,
  head: MultiVectorHead::JinaColbert,
  default_max_length: 300,
  keeps_cls_row: true,
  projection_in: 1024,
  projection_out: 128,
  projection_bias: false,
  normalize: true,
  score_reduction: ScoreReduction::Sum,
  query_marker: Some("[QueryMarker] "),
  document_marker: Some("[DocumentMarker] "),
  query_length: Some(32),
  attends_to_mask_tokens: true,
  masked_document_row_fill: MaskedRowFill::DtypeMinimum,
  position_scheme: Some(PositionScheme::Rotary),
  cpu: Support::Verified,
  metal: Support::Verified,
  cuda: Support::Untested,
  dtypes: DtypeSupport::verified(),
  license: "CC-BY-NC-4.0",
  size_gb: 1.12,
  phase: 4,
  weights: WeightsFormat::Safetensors,
  gated: false,
  accel_only_dtypes: &[],
};
