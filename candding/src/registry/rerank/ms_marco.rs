use candle_core::DType;

use crate::models::RerankHead;
use crate::registry::DtypeSupport;
use crate::registry::Family;
use crate::registry::Support;
use crate::registry::WeightsFormat;
use crate::registry::rerank::RerankInput;
use crate::registry::rerank::entry::RerankEntry;
use crate::rerank::ScoreActivation;
use crate::tokenizer::PairTruncationPolicy;

/// The cheapest of Phase 5's four candidates, and the only one already live-verified before any work of
/// Phase 5a Part 2 (`.superpowers/sdd/phase-5a-part-2-report.md`) began (`.superpowers/sdd/phase-5-facts.md` §1). Plain `BertForSequenceClassification` over `Family::Bert`,
/// already shipped; the one new thing this entry needs is its own head.
///
/// `score_activation: Identity` — **not measured here again**, since a live forward pass already exists: the
/// facts-gathering session ran `AutoModelForSequenceClassification.from_pretrained("cross-encoder/
/// ms-marco-MiniLM-L6-v2")` against the real, freshly fetched checkpoint (`transformers==5.16.1`, `scripts/.venv`,
/// the environment that serves every checkpoint whose own code is not remote) and read raw `.logits`, no sigmoid
/// applied anywhere in the call: `8.845855712890625` for a relevant (Berlin population) pair, `-11.245561599731445`
/// for an irrelevant (New York museum) one — a large, cleanly separated range matching the checkpoint's own
/// `config.json` field, `"sbert_ce_default_activation_function": "torch.nn.modules.linear.Identity"`, now grounded
/// in real numbers rather than only the config string. Script:
/// `.superpowers/sdd/evidence/phase-5-scratchpad/p5/measure_msmarco.py` (re-read for Phase 5a Part 2 rather than
/// re-run — the output `.superpowers/sdd/phase-5-facts.md` §1 recorded is quoted above verbatim and the script and
/// its numbers are unchanged).
///
/// `input: Pair { truncation: LongestFirst }` — the same live run's own third probe: an artificially long query and document
/// (400 repeated tokens each) tokenized with `tokenizer(query, doc, truncation=True, max_length=64)` — the plain
/// call, no explicit strategy — kept 30 real query tokens and 31 real document tokens (61 real-token budget once
/// `[CLS]` and two `[SEP]`s are reserved), a near-even split. This is `transformers`' own library-wide default
/// pair-truncation strategy when `truncation=True` is passed as a bare boolean, `longest_first`: alternately trim
/// whichever side is currently longer, never a fixed per-side cap.
///
/// Environment: `scripts/.venv` (the main project — plain `transformers`/`AutoModelForSequenceClassification`,
/// no remote code, no `trust_remote_code` needed for this checkpoint).
///
/// Fetched into the real `~/.cache/huggingface/hub` at commit `233902d25c440f23af6f7d6e94d2946bac0bee0a`
/// (`cargo run -q -p candding-cli -- fetch cross-encoder/ms-marco-MiniLM-L6-v2`); `model.safetensors` is
/// 90 870 598 bytes (confirmed directly, `stat -f%z` against the real cached blob), the only weight file this
/// `WeightsFormat::Safetensors` entry fetches beyond the small JSON/vocabulary files every entry needs. Licence
/// Apache-2.0, not gated (`curl -s https://huggingface.co/api/models/cross-encoder/ms-marco-MiniLM-L6-v2`).
///
/// **F32, verified against this exact commit** on both devices this machine has, all 81 pairs, none excluded:
/// worst pair `5.722e-6` on the processor and `3.815e-6` on Metal, under the global `1e-4`.
///
/// **Half precision**, held to twice PyTorch's own worst deviation on the same pairs
/// (`tests/support/rerank/tolerance.rs`). F16: candle's worst pair is `9.537e-2` on the processor and `7.480e-3`
/// on Metal; PyTorch's is `4.838e-3` on the CPU and `6.487e-3` on MPS, a ceiling of `1.297e-2`. F16 is therefore
/// accelerator-only. BF16: candle's worst pair on Metal is `6.841e-2`; PyTorch's is `7.547e-2` on the CPU and
/// `5.136e-2` on MPS, a ceiling of `1.509e-1`. BF16 is therefore verified on Metal, and refused on the processor
/// as it is for every entry.
pub(super) const MS_MARCO_MINILM_L6_V2: RerankEntry = RerankEntry {
  id: "cross-encoder/ms-marco-MiniLM-L6-v2",
  family: Family::Bert,
  head: RerankHead::BertPooler,
  default_max_length: 512,
  score_activation: ScoreActivation::Identity,
  input: RerankInput::Pair {
    truncation: PairTruncationPolicy::LongestFirst,
  },
  // `Family::Bert` has no ALiBi at all, so `RerankEntry::alibi_variant`'s own question does not apply here.
  alibi_variant: None,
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
  size_gb: 0.09,
  phase: 5,
  weights: WeightsFormat::Safetensors,
  gated: false,
  accel_only_dtypes: &[DType::F16],
  cell_exceptions: &[],
};
