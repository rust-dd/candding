use candle_core::DType;

use crate::models::RerankHead;
use crate::models::xlm_roberta_flash::PositionScheme;
use crate::registry::DtypeSupport;
use crate::registry::Family;
use crate::registry::Support;
use crate::registry::WeightsFormat;
use crate::registry::rerank::RerankInput;
use crate::registry::rerank::entry::RerankEntry;
use crate::rerank::ScoreActivation;

/// The last of the eight rerankers the roadmap names, `jinaai/jina-reranker-v2-base-multilingual` at
/// `9cfeff2df7d40d1b78e75e5e9cebec92a99813c9` (`.superpowers/sdd/phase-5c-facts.md`): an XLM-RoBERTa base encoder in
/// the flash layout, 12 layers of fused `Wqkv` and post-norm blocks at hidden size 768, 278 437 633 parameters in one
/// 556 892 306-byte `model.safetensors` of BF16. Licence CC-BY-NC-4.0, which keeps it out of every CI workflow
/// (`tests/workflow_license_exclusion.rs`); not gated.
///
/// **Encoder.** `Family::XlmRobertaFlash` with `PositionScheme::Absolute`: a learned `[1026, 768]` position table,
/// numbered from the ids as the reference's `create_position_ids_from_input_ids` numbers them: `pad_token_id + 1`
/// onward for every id but the pad id, so 1024 positions are usable, and `pad_token_id` for the pad id, which the
/// padding holds and the text `<pad>` encodes to. Skipping the table moves a logit by up to 4.45 and numbering it from
/// 0 by up to 0.76 (facts §4); numbering by the row's length moved the score of a document with `<pad>` in it by up to
/// `8.1e-2` (`phase-5c-review.md` I1). `config.json` names no `model_type`, so the rerank builder reaches the family
/// through this entry's family, and the load refuses a `config.json` whose `position_embedding_type` is not `absolute`.
///
/// **Head and score.** `RerankHead::RobertaClassificationHead`, `classifier.dense`, `tanh`, `classifier.out_proj` on
/// the first position, no pooler; `ScoreActivation::Sigmoid` after the upcast, as the checkpoint's own
/// `compute_score` and `rerank` both report it (facts §1).
///
/// **Input.** `RerankInput::Windowed`, the checkpoint's own `rerank`: the query cut to 512 ids with its special tokens,
/// the document cut into windows of `1024 - query ids - 2` tokens, one starting every window less 80, the last
/// aligned to the document's end, and the document scored by its best window (facts §3). `default_max_length` 1024 is
/// the table's limit; the reference raises `IndexError` at 1025, and a windowed input refuses a maximum below twice its
/// query cap, so 1024 is the one length this entry runs at.
///
/// **Reference.** The checkpoint's own `rerank`, one pair per call, in `scripts/remote-code` at the pinned commit with
/// float32 passed explicitly (`scripts/rerank/jinaai__jina-reranker-v2-base-multilingual.json`); 17 of the 81 pairs are
/// windowed or have their query capped, and two generations wrote byte-identical fixtures. PyTorch's own worst
/// deviation from that float32 matrix through the same path is `5.260e-4` on the CPU and `6.780e-4` on MPS at F16,
/// a ceiling of `1.356e-3`, and `2.814e-3` and `3.225e-3` at BF16, a ceiling of `6.450e-3`.
///
/// **F32, verified against this exact commit** on both devices this machine has, all 81 pairs, none excluded, with
/// the ranking check: worst pair `1.416e-6` on the processor and `6.109e-7` on Metal, under the global `1e-4`. For
/// scale, PyTorch moves a score by up to `1.19e-6` between its CPU and MPS float32 and by up to `5.4e-7` with the
/// batch a window lands in (facts §5, §7).
///
/// **Half precision.** F16: candle's Metal worst pair is `8.883e-4`, under the ceiling, so F16 is verified on Metal; on
/// the processor it stops at `scores[1][1]`, whose difference of `3.362e-3` is past the `1.356e-3` ceiling, and its
/// worst over the two rows it scored is `6.125e-3`, nine times the larger of PyTorch's two, so F16 is accelerator-only.
/// BF16: candle's Metal worst pair is `5.786e-3`, under the ceiling, so BF16 is verified on Metal, and refused on the
/// processor as it is for every entry. CUDA is untested.
pub(super) const JINA_RERANKER_V2_BASE_MULTILINGUAL: RerankEntry = RerankEntry {
  id: "jinaai/jina-reranker-v2-base-multilingual",
  family: Family::XlmRobertaFlash,
  head: RerankHead::RobertaClassificationHead,
  default_max_length: 1024,
  score_activation: ScoreActivation::Sigmoid,
  input: RerankInput::Windowed {
    query_cap: 512,
    overlap: 80,
  },
  alibi_variant: None,
  position_scheme: Some(PositionScheme::Absolute),
  default_dtype: DType::F32,
  cpu: Support::Verified,
  metal: Support::Verified,
  cuda: Support::Untested,
  dtypes: DtypeSupport::verified(),
  license: "CC-BY-NC-4.0",
  size_gb: 0.56,
  phase: 5,
  weights: WeightsFormat::Safetensors,
  gated: false,
  accel_only_dtypes: &[DType::F16],
  cell_exceptions: &[],
};
