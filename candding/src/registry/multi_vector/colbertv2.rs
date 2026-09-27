use crate::models::MultiVectorHead;
use crate::multi_vector::MaskedRowFill;
use crate::multi_vector::ScoreReduction;
use crate::registry::DtypeSupport;
use crate::registry::Family;
use crate::registry::Support;
use crate::registry::WeightsFormat;
use crate::registry::multi_vector::entry::MultiVectorEntry;

/// The original Stanford ColBERTv2 checkpoint: a plain `bert-base-uncased`-shaped encoder (`model_type: "bert"`,
/// confirmed against its own published `config.json`) with a bias-free `linear.weight (128, 768)` at the root of
/// the same `model.safetensors` its encoder reads — no second file, unlike `BAAI/bge-m3`'s own
/// `colbert_linear.pt`. Independently confirmed by a range request against `resolve/main/model.safetensors`
/// (header length 23536 bytes, matching `.superpowers/sdd/phase-4-facts.md` §1.3 exactly): `linear.weight` is
/// `F32 [128, 768]` with no accompanying `linear.bias` anywhere in the header's 201 tensors.
///
/// This checkpoint's own `artifact.metadata` predates the `query_token_id`/`doc_token_id` keys later checkpoints
/// carry (`"version": "colbert-v0.4"`, dated Oct 29 2021 — refetched directly for this entry, not only read from
/// the facts file: `curl -sL https://huggingface.co/colbert-ir/colbertv2.0/raw/main/artifact.metadata` has
/// neither key). The reference loader's own fallback for a checkpoint with no explicit marker ids
/// (`sentence-transformers==6.0.1`, `multi_vector_encoder/model.py`'s `_maybe_load_stanford_metadata`) is the
/// classic convention: `"[unused0] "` for the query, `"[unused1] "` for the document, each the checkpoint's own
/// reserved WordPiece vocabulary slot (ids 1 and 2 in its 30522-entry vocabulary, confirmed directly:
/// `curl -sL .../vocab.txt | grep -n '^\[unused0\]$'` returns line 2). `keeps_cls_row: true` — the opposite of
/// `BAAI/bge-m3`'s own convention — and `score_reduction: ScoreReduction::Sum` — the opposite of its own default
/// too — are both measured from this same reference source (`similarity_fn_name` defaults to `"maxsim"`, the
/// unscaled sum; the `Dense` module the reference builds for this architecture is never preceded by a row-drop),
/// not assumed to match either half-milestone-old entry's own numbers.
///
/// `masked_document_row_fill: MaskedRowFill::DtypeMinimum` — this checkpoint's own reference loader is
/// `sentence-transformers`'s `HF_ColBERT` pipeline (§1.4's own source), whose `maxsim` fills a masked document
/// row with the dtype minimum, the opposite of `BAAI/bge-m3`'s own `FlagEmbedding` convention (`MaskedRowFill`'s
/// own doc names both). Unreachable today: `multi_vector::late_interaction_score_for` takes no document mask.
///
/// `default_max_length: 180` is `doc_maxlen`, a **truncation cap** for documents, not a padding target — measured
/// live on the architecturally identical smaller sibling (`answerai_colbert_small.rs`'s own doc, §2.2's live
/// run): five different documents of five different real lengths each returned that many rows, none padded to a
/// common width. `query_length: Some(32)` is the separate, genuinely fixed contract the query side carries
/// instead. `attends_to_mask_tokens: false`: this checkpoint's own self-attention cannot see the `[MASK]`-
/// expansion positions a padded query carries past its real content — the fact `jinaai/jina-colbert-v2`'s own
/// entry states the opposite of, measured in each checkpoint's own training metadata rather than assumed shared.
///
/// Licence MIT, not gated — both read directly from `curl -s https://huggingface.co/api/models/colbert-ir/
/// colbertv2.0`. `size_gb: 0.44` is `model.safetensors`'s own published size (438 349 816 bytes, from the same
/// API call's `?blobs=true` listing), the only file this entry's `WeightsFormat::Safetensors` fetches beyond the
/// small JSON/vocabulary files every entry needs.
///
/// Verified on 2026-09-20 against this exact commit, every dtype passing its golden suite on both devices —
/// computed on every cell but one, which `resolve_dtype` refuses outright rather than computes — a cleaner
/// outcome than either sibling entry in this registry (`BAAI/bge-m3`'s own head misses F16/BF16 everywhere):
/// `cargo test -p candding --features model-tests --test golden_multi_vector colbertv2:: -- --test-threads=1`
/// (F32, 6/6, 20.63s), `CANDDING_TEST_DEVICE=auto cargo test -p candding --features metal,model-tests --test
/// golden_multi_vector colbertv2:: -- --test-threads=1` (F32, 6/6, 1.38s), the same two commands with
/// `colbertv2_f16::` (4/4, 8.40s CPU / 0.72s Metal) and `colbertv2_bf16::` (4/4, 0.00s CPU — refused
/// unconditionally by `resolve_dtype`, the same refusal every catalog entry gets, not a real forward pass; 4/4,
/// 1.02s Metal — a real one). Every fixture's rows, the full 81-pair score matrix and determinism all measured
/// for real at F32 and F16 on both devices and at BF16 on Metal; six modules, five real forward passes and one
/// refusal, the identical compute-versus-refusal shape `BGE_M3_MULTI_VECTOR`'s own doc names for the same
/// combination.
///
/// **Re-verified live on 2026-09-21 against this commit**, closing the one gap `.superpowers/sdd/
/// phase-4-facts.md:548` names by name: the facts-gathering survey itself never ran this checkpoint, only its
/// architecturally identical sibling (`answerai_colbert_small.rs`'s own §2.2 citation) — this golden suite is a
/// second, independent live run, not the survey, but it is a live run, fetching this checkpoint's real 438 MB
/// `model.safetensors` fresh (no prior local cache) and forward-passing it for real on every module but the one
/// `resolve_dtype` refuses outright: all six of `colbertv2::` (6/6, 27.83s CPU / 1.63s Metal), `colbertv2_f16::`
/// (4/4, 8.10s CPU / 1.48s Metal) and `colbertv2_bf16::` (4/4, 0.00s CPU refusal / 1.08s Metal) pass.
pub(super) const COLBERTV2_MULTI_VECTOR: MultiVectorEntry = MultiVectorEntry {
  id: "colbert-ir/colbertv2.0",
  family: Family::Bert,
  head: MultiVectorHead::StanfordColbert,
  default_max_length: 180,
  keeps_cls_row: true,
  projection_in: 768,
  projection_out: 128,
  projection_bias: false,
  normalize: true,
  score_reduction: ScoreReduction::Sum,
  query_marker: Some("[unused0] "),
  document_marker: Some("[unused1] "),
  query_length: Some(32),
  attends_to_mask_tokens: false,
  masked_document_row_fill: MaskedRowFill::DtypeMinimum,
  position_scheme: None,
  cpu: Support::Verified,
  metal: Support::Verified,
  cuda: Support::Untested,
  dtypes: DtypeSupport {
    f32: Support::Verified,
    f16: Support::Verified,
    bf16: Support::Verified,
  },
  license: "MIT",
  size_gb: 0.44,
  phase: 4,
  weights: WeightsFormat::Safetensors,
  gated: false,
  accel_only_dtypes: &[],
};
