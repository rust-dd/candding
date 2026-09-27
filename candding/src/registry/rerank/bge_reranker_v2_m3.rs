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

/// The second of Phase 5a Part 3 (`.superpowers/sdd/phase-5a-part-3-report.md`)'s two `RerankHead::RobertaClassificationHead` entries — the "nearly free" sibling
/// `docs/superpowers/specs/2026-09-22-candding-phase-5a-design.md`'s own ordering names: identical head shape,
/// identical reference (`FlagEmbedding`'s `FlagReranker`, the same `encoder_only/base.py` class
/// `BAAI/bge-reranker-base` uses — confirmed both ids map to `RerankerModelClass.ENCODER_ONLY_BASE` in
/// `FlagEmbedding.inference.reranker.model_mapping.AUTO_RERANKER_MAPPING`), identical truncation mechanism, over
/// `xlm-roberta-large` scale rather than `-base` (`.superpowers/sdd/phase-5-facts.md` §3.1: `_name_or_path:
/// "BAAI/bge-m3"`, `hidden_size: 1024`, `num_hidden_layers: 24`, `max_position_embeddings: 8194`) — byte-for-byte
/// the same encoder shape `BAAI/bge-m3`'s own dense, sparse and multi-vector heads already run and already mark
/// `Support::Verified`, the cheapest of the two `bge` rerankers to trust for exactly that reason (the Phase 5a
/// Part 3 brief). Confirmed the encoder tensors carry the identical `roberta.` prefix `bge-reranker-base` does (a fresh
/// safetensors header range-request,
/// `.superpowers/sdd/evidence/phase-5-scratchpad/p5c/13-both-bge-safetensors-headers.txt`: `top-level prefixes:
/// ['classifier', 'roberta']`, `classifier.dense.{weight,bias} [1024,1024]/[1024]`,
/// `classifier.out_proj.{weight,bias} [1,1024]/[1]`, no `pooler` tensor) — not merely assumed from the sibling.
///
/// **`score_activation: Identity`** — same class, same construction default (`FlagReranker(id, ...)`'s own
/// `normalize: bool = False`), confirmed against this checkpoint's own model card rather than assumed from its
/// sibling: `BAAI/bge-reranker-v2-m3`'s README ("Using FlagEmbedding") shows `score =
/// reranker.compute_score(['query', 'passage']); print(score) # -5.65234375` as the primary example, with `# You
/// can map the scores into 0-1 by set "normalize=True"` and a *second*, explicitly-opt-in call immediately after it
/// (`.superpowers/sdd/evidence/phase-5-scratchpad/p5c/06-bge-reranker-v2-m3-README.md` lines 58-74) — the roadmap's
/// own "sigmoid optional" phrase matches this card's own wording almost verbatim. The primary, unflagged example is
/// what this entry's `Identity` matches.
///
/// **`input: Pair { truncation: PreserveQueryToThreeQuarters }`** — identical mechanism to `BAAI/bge-reranker-base`, same
/// installed source, `query_max_length` defaulting to `max_length * 3 // 4`.
///
/// **`default_max_length: 512`, not `1024` or `8192`, confirmed rather than assumed from the wider tokenizer.**
/// This checkpoint's own `tokenizer_config.json` declares `model_max_length: 8192` (matching `bge-m3`'s own
/// 8194-position encoder), and its README's own "For LLM-based reranker" section shows a *different* checkpoint
/// class's own `get_inputs(..., max_length=1024)` helper — but that block is `BAAI/bge-reranker-v2-gemma`'s own
/// code (a decoder-only sibling, `FlagLLMReranker`), copy-pasted into the shared README template, not this
/// checkpoint's own. This checkpoint's own "Using Huggingface transformers" → "For normal reranker" section (the
/// one explicitly naming `bge-reranker-base`/`-large`/`-v2-m3` together) calls `tokenizer(pairs, ...,
/// max_length=512)` (`.superpowers/sdd/evidence/phase-5-scratchpad/p5c/06-bge-reranker-v2-m3-README.md` line 121) —
/// the identical 512 its sibling uses, and `FlagEmbedding`'s own `BaseReranker.__init__`'s class-level default
/// (`max_length: int = 512`) applies regardless of checkpoint, unconditionally. The wider tokenizer and the wider
/// encoder both go unused by this entry's own default, exactly as measured, not as a checkpoint-scale assumption
/// would predict.
///
/// **Ships no modelling code of its own** — same fresh `?blobs=true` listing `BAAI/bge-reranker-base`'s own doc
/// cites, checked for both ids in the same pass
/// (`.superpowers/sdd/evidence/phase-5-scratchpad/p5c/10-both-bge-file-listings.txt`): only `config.json`, weights,
/// tokenizer files and five PNG assets, no `.py` file and no `auto_map`.
///
/// **F32, verified against this exact commit** on both devices this machine has, all 81 pairs, none excluded:
/// worst pair `2.432e-5` on the processor and `2.003e-5` on Metal, under the global `1e-4`.
///
/// **Half precision**, held to twice PyTorch's own worst deviation on the same pairs
/// (`tests/support/rerank/tolerance.rs`). F16: candle's worst pair is `4.091e-1` on the processor and `1.309e-2`
/// on Metal; PyTorch's is `1.071e-2` on the CPU and `1.468e-2` on MPS, a ceiling of `2.937e-2`. F16 is therefore
/// accelerator-only. BF16: candle's worst pair on Metal is `1.377e-1`; PyTorch's is `1.591e-1` on the CPU and
/// `9.554e-2` on MPS, a ceiling of `3.183e-1`. BF16 is therefore verified on Metal, and refused on the processor as
/// it is for every entry.
pub(super) const BGE_RERANKER_V2_M3: RerankEntry = RerankEntry {
  id: "BAAI/bge-reranker-v2-m3",
  family: Family::XlmRoberta,
  head: RerankHead::RobertaClassificationHead,
  default_max_length: 512,
  score_activation: ScoreActivation::Identity,
  input: RerankInput::Pair {
    truncation: PairTruncationPolicy::PreserveQueryToThreeQuarters,
  },
  alibi_variant: None,
  position_scheme: None,
  default_dtype: DType::F32,
  cpu: Support::Verified,
  metal: Support::Verified,
  cuda: Support::Untested,
  dtypes: DtypeSupport::verified(),
  license: "Apache-2.0",
  size_gb: 2.27,
  phase: 5,
  weights: WeightsFormat::Safetensors,
  gated: false,
  accel_only_dtypes: &[DType::F16],
  cell_exceptions: &[],
};
