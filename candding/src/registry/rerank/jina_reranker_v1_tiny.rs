use candle_core::DType;

use crate::models::RerankHead;
use crate::models::jina_bert::AlibiSlopeVariant;
use crate::registry::DtypeSupport;
use crate::registry::Family;
use crate::registry::Support;
use crate::registry::WeightsFormat;
use crate::registry::rerank::RerankInput;
use crate::registry::rerank::entry::RerankEntry;
use crate::rerank::ScoreActivation;
use crate::tokenizer::PairTruncationPolicy;

/// The other checkpoint sharing `RerankHead::BertPooler`, over `Family::JinaBert` rather than `Family::Bert` —
/// the same head shape, a different encoder underneath it, told apart at load time by `loader::
/// read_architecture`'s own `model_type`/`position_embedding_type` resolution (`.superpowers/sdd/
/// phase-5-facts.md` §4.1: `model_type: "bert"`, `position_embedding_type: "alibi"`, the exact pair that function
/// already routes to `"jina_bert"`).
///
/// `score_activation: Sigmoid` — **this corrects the facts file's own reading of this checkpoint**
/// (`.superpowers/sdd/phase-5-facts.md` §4.2: "No activation is applied inside the model... confirmed by this
/// forward body carrying no sigmoid of its own"), which is true of `JinaBertForSequenceClassification.forward`
/// alone but stops short of the same class's own `compute_score` method (`modeling_bert.py:2078`, fetched and
/// read in full in Phase 5a Part 2 (`.superpowers/sdd/phase-5a-part-2-report.md`)), which the checkpoint's own model card documents as method 3 of "how to use this
/// model" via plain `transformers` — not a one-off example in a markdown file, a method defined on the model
/// class itself: `scores = self.forward(**inputs, ...).logits.view(-1).float(); scores =
/// torch.sigmoid(scores)`, applied unconditionally, no opt-out. Live-verified rather than only read:
/// `.superpowers/sdd/evidence/phase-5-scratchpad/p5b/measure_jina_v1_live.py`
/// (`.superpowers/sdd/evidence/phase-5-scratchpad/p5b/09-measure-jina-v1-live.txt`) loaded the real
/// checkpoint (`AutoModelForSequenceClassification.from_pretrained(id, num_labels=1, trust_remote_code=True)` —
/// the model card's own required `num_labels=1`, since this repository's `config.json` declares neither
/// `num_labels` nor `id2label` and `AutoConfig`'s generic default of 2 disagrees with the real, published
/// single-output `classifier.weight [1, 384]`, so the state dict fails to load without it) and confirmed
/// `compute_score` exactly equals `sigmoid(forward().logits)` to the printed precision: a relevant Berlin pair's
/// raw logit `2.7397727966308594` against `compute_score`'s own `0.9393332004547119` (`torch.sigmoid` of the
/// same value, bit-identical), an irrelevant NYC-museum pair's raw logit `-1.004733920097351` against
/// `compute_score`'s `0.26801177859306335` (matching `sigmoid(-1.004733920097351) = 0.2680116891860962` to
/// within batching-order floating-point noise). candding's own `RerankModel::forward` is the structural
/// counterpart of this checkpoint's bare `forward`, not of `compute_score`'s own tokenize-batch-score wrapper
/// (`embed::rerank::TextCrossEncoder::rerank` is that counterpart instead), so the registry, not the model
/// method name, is what has to carry which of the two the reported score matches — `Sigmoid` here means
/// `RerankScore::value` matches `compute_score`'s own output, the checkpoint's own blessed one, not the bare
/// logit `forward` alone would return.
///
/// `input: Pair { truncation: LongestFirst }` — **measured live in Phase 5a Part 2**, not assumed from `ms-marco`'s own
/// figure by architectural similarity the way the Phase 5 facts file left it (`.superpowers/sdd/phase-5-facts.md`
/// §4.3, explicit about the gap). Script:
/// `.superpowers/sdd/evidence/phase-5-scratchpad/p5b/measure_jina_v1_truncation.py`, run against the real,
/// published `tokenizer.json` (`AutoTokenizer.from_pretrained("jinaai/jina-reranker-v1-tiny-en",
/// trust_remote_code=True)`, `transformers==4.57.1`, `scripts/remote-code`). This tokenizer is `RobertaTokenizerFast`
/// and its pair template is `<s> query </s></s> document </s>` — a **double** separator between the two segments,
/// not BERT's single `[SEP]` — which the probe accounts for explicitly rather than reusing `measure_msmarco.py`'s
/// own single-`[SEP]` index arithmetic unchanged (an early version of the same probe misread the second half of
/// that double separator as "zero document tokens kept," corrected before this entry was written). Three
/// measurements: a 400/400-repeated-word overlong pair split 30/30 at `max_length=64`, 14/14 at `max_length=32`
/// and 62/62 at `max_length=128` — an even split at every budget tried; a 7-real-token query against a long
/// document at `max_length=64` left the query untouched at all 7 tokens while the document absorbed the entire
/// remaining budget (53 tokens), ruling out a fixed fractional query cap (`PreserveQueryToThreeQuarters` would
/// have capped it at 48). Both signatures are `transformers`' own library-wide default pair-truncation strategy
/// when `truncation=True` is passed as a bare boolean — `longest_first` — confirmed rather than assumed, and
/// confirmed identical to `ms-marco`'s own measured figure rather than merely presumed to match it.
///
/// Environment: `scripts/remote-code` (`trust_remote_code=True`, needed for this checkpoint's own
/// `configuration_bert.py`/`modeling_bert.py`, already fetched and read in full during the facts-gathering survey
/// — `einops` is not one of this repository's own dependencies, so the environment gap Phase 5's facts file found
/// for `jinaai/xlm-roberta-flash-implementation` (§8.5) does not apply here).
///
/// Fetched into the real `~/.cache/huggingface/hub` at commit `aca45de6945b5dc6399abcd2a9c55ded5dc9111f`
/// (`cargo run -q -p candding-cli -- fetch jinaai/jina-reranker-v1-tiny-en`); `model.safetensors` is 66 100 274
/// bytes (confirmed directly against the real cached blob), candding's own loader needing none of the
/// checkpoint's own `.py` remote-code files — it re-implements `Family::JinaBert`'s architecture natively. Licence
/// Apache-2.0, not gated (`curl -s https://huggingface.co/api/models/jinaai/jina-reranker-v1-tiny-en`).
///
/// **F32, verified against this exact commit** on both devices this machine has, all 81 pairs, none excluded:
/// worst pair `1.669e-6` on the processor and `1.907e-6` on Metal, under the global `1e-4`.
///
/// **Half precision**, held to twice PyTorch's own worst deviation on the same pairs
/// (`tests/support/rerank/tolerance.rs`). F16: candle's worst pair is `1.053e-2` on the processor and `1.549e-3`
/// on Metal; PyTorch's is `1.107e-3` on the CPU and `2.857e-3` on MPS, a ceiling of `5.713e-3`. F16 is therefore
/// accelerator-only. BF16: candle's worst pair on Metal is `5.140e-3`; PyTorch's is `2.457e-2` on the CPU and
/// `2.250e-2` on MPS, a ceiling of `4.913e-2`. BF16 is therefore verified on Metal, and refused on the processor
/// as it is for every entry.
///
/// **Root-caused and fixed on 2026-09-22, same day.** The `7.09e-2` worst-pair figure this doc used to carry
/// (against `ms-marco`'s own `5.7e-6`) was not accumulated arithmetic and not a `head_dim` effect — `head_dim: 32`
/// merely made this the first checkpoint to exercise a bug that any non-power-of-two head count could have
/// shown. `Family::JinaBert`'s shared `AlibiBias` computed the *canonical* interpolated-tail slope formula
/// unconditionally (`jinaai/jina-bert-implementation`'s own `_get_alibi_head_slopes`, the shared repository every
/// one of the six shipped embeddings checkpoints' `auto_map` names), but this checkpoint's own `auto_map` does not
/// name that repository — it bundles its own `modeling_bert.py`, whose own `_get_alibi_head_slopes` halves that
/// tail with the comment `# quick fix on large jump at header=12` (commit
/// `aca45de6945b5dc6399abcd2a9c55ded5dc9111f`, fetched and read directly). A live forward pass of the real
/// checkpoint, patched to use the *canonical* (undivided) slopes instead of its own bundled code, matched
/// candding's already-recorded output to `6e-7` on the ten CLS components checked, where the checkpoint's own
/// unpatched code disagreed by `1.03e-2` on the same ten — proof the divergence was entirely this formula, not
/// anything else in the shared encoder. Fixed by `models::jina_bert::alibi::AlibiSlopeVariant` (`Canonical` /
/// `HalvedInterpolatedTail`) and this entry's own `alibi_variant` field below; the six shipped embeddings
/// checkpoints are unaffected by construction (their dense dispatch always passes `Canonical`, the same,
/// unconditional computation as before this fix existed) and this was independently confirmed for the one
/// already-shipped checkpoint that shares this one's twelve-head count
/// (`jinaai/jina-embeddings-v2-base-en`, golden suite re-run clean after this fix). Post-fix, measured the same
/// way as before: worst pair `1.67e-6` on CPU, `1.9e-6` on Metal — `ms-marco`'s own "effectively exact" regime,
/// not a widened tolerance around an unexplained number. `RerankTolerance::F32_CPU`/`F32_ACCEL` (`tests/support/
/// rerank/tolerance.rs`) now match the crate's own general dense full-precision bar, `1e-4`, not the `8e-2`
/// placeholder this doc used to carry. Full trace: `.superpowers/sdd/jina-bert-narrow-head-report.md`.
///
/// One real bug **was** found and fixed reaching this state, in the head shared by both entries, not in this
/// checkpoint's own encoder: `models::rerank::bert_pooler::BertPoolerRerank::forward`'s CLS extraction
/// (`pooling::pool(Pooling::Cls, ..)`) is a `narrow`+`squeeze` view, and feeding that view straight into the
/// pooler's `Linear` (no intervening dtype cast to materialize it, unlike the dense pipeline's own `TextEmbedding::
/// embed_chunk`) crashed Metal outright — `Candle(Metal error Invalid matmul arguments ...)` — while the CPU
/// backend silently tolerated the same non-contiguous input. Fixed with one added `.contiguous()` call; both
/// `ms-marco` and this checkpoint's own Metal runs above are post-fix.
pub(super) const JINA_RERANKER_V1_TINY_EN: RerankEntry = RerankEntry {
  id: "jinaai/jina-reranker-v1-tiny-en",
  family: Family::JinaBert,
  head: RerankHead::BertPooler,
  default_max_length: 512,
  score_activation: ScoreActivation::Sigmoid,
  input: RerankInput::Pair {
    truncation: PairTruncationPolicy::LongestFirst,
  },
  alibi_variant: Some(AlibiSlopeVariant::HalvedInterpolatedTail),
  position_scheme: None,
  default_dtype: DType::F32,
  cpu: Support::Verified,
  metal: Support::Verified,
  cuda: Support::Untested,
  dtypes: DtypeSupport {
    f32: Support::Verified,
    f16: Support::Verified,
    bf16: Support::Verified,
  },
  license: "Apache-2.0",
  size_gb: 0.07,
  phase: 5,
  weights: WeightsFormat::Safetensors,
  gated: false,
  accel_only_dtypes: &[DType::F16],
  cell_exceptions: &[],
};
