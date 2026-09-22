use crate::models::RerankHead;
use crate::registry::DtypeSupport;
use crate::registry::Family;
use crate::registry::Support;
use crate::registry::WeightsFormat;
use crate::registry::rerank::entry::RerankEntry;
use crate::rerank::ScoreActivation;
use crate::tokenizer::PairTruncationPolicy;

/// The cheapest of this phase's four candidates, and the only one already live-verified before any Part 2 work
/// began (`.superpowers/sdd/phase-5-facts.md` §1). Plain `BertForSequenceClassification` over `Family::Bert`,
/// already shipped; the one new thing this entry needs is its own head.
///
/// `score_activation: Identity` — **not measured here again**, since a live forward pass already exists: the
/// facts-gathering session ran `AutoModelForSequenceClassification.from_pretrained("cross-encoder/
/// ms-marco-MiniLM-L6-v2")` against the real, freshly fetched checkpoint (`transformers==5.16.1`, `scripts/.venv`,
/// the environment that serves every checkpoint whose own code is not remote) and read raw `.logits`, no sigmoid
/// applied anywhere in the call: `8.845855712890625` for a relevant (Berlin population) pair, `-11.245561599731445`
/// for an irrelevant (New York museum) one — a large, cleanly separated range matching the checkpoint's own
/// `config.json` field, `"sbert_ce_default_activation_function": "torch.nn.modules.linear.Identity"`, now grounded
/// in real numbers rather than only the config string. Script: `scripts/p5/measure_msmarco.py`
/// (`/private/tmp/claude-501/.../scratchpad/p5/measure_msmarco.py`, re-read for this part rather than re-run —
/// the facts session's own output is quoted above verbatim and the script and its numbers are unchanged).
///
/// `pair_truncation: LongestFirst` — the same live run's own third probe: an artificially long query and document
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
/// **Verified on 2026-09-22 against this exact commit**, every dtype passing its golden suite (81 pairs, none
/// excluded) on both devices this machine has: `cargo test -p candding --features model-tests --test golden_rerank
/// ms_marco:: -- --test-threads=1` (F32, 4/4, 19.56s), `CANDDING_TEST_DEVICE=auto cargo test -p candding --features
/// metal,model-tests --test golden_rerank ms_marco:: -- --test-threads=1` (F32, 4/4, 1.42s), the same two commands
/// with `ms_marco_f16::` (1/1, 10.22s CPU / 1.07s Metal, both real forward passes) and `ms_marco_bf16::` (1/1,
/// 0.00s CPU — refused unconditionally, candle has no CPU BF16 matmul, the same refusal every catalog entry gets,
/// not a real forward pass; 1/1, 1.07s Metal — a real one). Every pair's score measured for real at F32 and F16 on
/// both devices and at BF16 on Metal; six modules, five real forward passes and one refusal per device.
///
/// Worst measured deviation across all 81 pairs at F32 on either device: `5.7e-6` — effectively exact, the
/// tightest figure of any entry this milestone's own `RerankTolerance::F32_CPU` doc names (see that doc for why
/// the column is not set to this checkpoint's own figure: `jinaai/jina-reranker-v1-tiny-en` needs the headroom).
pub(super) const MS_MARCO_MINILM_L6_V2: RerankEntry = RerankEntry {
  id: "cross-encoder/ms-marco-MiniLM-L6-v2",
  family: Family::Bert,
  head: RerankHead::BertPooler,
  default_max_length: 512,
  score_activation: ScoreActivation::Identity,
  pair_truncation: PairTruncationPolicy::LongestFirst,
  // `Family::Bert` has no ALiBi at all, so `RerankEntry::alibi_variant`'s own question does not apply here.
  alibi_variant: None,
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
  accel_only_dtypes: &[],
};
