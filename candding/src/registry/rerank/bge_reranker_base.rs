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

/// The first of Phase 5a Part 3 (`.superpowers/sdd/phase-5a-part-3-report.md`)'s two `RerankHead::RobertaClassificationHead` entries — plain `xlm-roberta-base` scale
/// over `Family::XlmRoberta`, already shipped (`.superpowers/sdd/phase-5-facts.md` §2.1: `_name_or_path:
/// "xlm-roberta-base"`, `hidden_size: 768`, `num_hidden_layers: 12`).
///
/// **`score_activation: Identity`** — resolved in Phase 5a Part 3 from the installed `FlagEmbedding==1.4.2`'s own source
/// (`scripts/.venv/lib/python3.13/site-packages/FlagEmbedding/inference/reranker/encoder_only/base.py`,
/// `BaseReranker.__init__`, `normalize: bool = False`, line 50; `compute_score_single_gpu`, `if normalize is
/// None: normalize = self.normalize`, line 109), which the facts file's own §2.2 and the roadmap's own "sigmoid
/// optional" both name but leave unmeasured — the exact "FlagEmbedding's own default for its normalize flag" the
/// facts file lists among what it could not measure. Both `compute_score`'s own public signature
/// (`AbsReranker.compute_score`, `abc/inference/AbsReranker.py`) and `FlagReranker(model_name_or_path, ...)`'s
/// own constructor default a caller who passes nothing gets `normalize=False`, i.e. the raw logit, not a
/// sigmoid-activated probability. Confirmed against the checkpoint's own published model card
/// (`README.md`, "Using FlagEmbedding"): `score = reranker.compute_score(['query', 'passage']); print(score) #
/// -5.65234375` — an unbounded, negative number, not a `[0, 1]` probability — is the primary, first-shown
/// example; no `normalize=True` example appears anywhere in this checkpoint's own card at all (its sibling
/// `BAAI/bge-reranker-v2-m3`'s card shows one as a separate, explicitly-opt-in second example — see that entry's
/// own doc). `sentence-transformers`' generic `CrossEncoder` fallback (`get_default_activation_fn`, `Sigmoid`
/// when `num_labels == 1`) is a real, second library that can load this exact checkpoint and would disagree, but
/// the project's own roadmap (`website/content/docs/roadmap.mdx`: "Golden scores come from ... FlagEmbedding for
/// the two bge rerankers") already names FlagEmbedding as this checkpoint's reference, not
/// `sentence-transformers` — the "third [checkpoint in the design doc's own three-way split] is ambiguous
/// between two libraries" is resolved by that prior decision, not re-litigated here.
///
/// **`input: Pair { truncation: PreserveQueryToThreeQuarters }`** — read from the same installed `FlagEmbedding` source,
/// `compute_score_single_gpu` (lines 102-155): `query_max_length` defaults to `max_length * 3 // 4` when neither
/// the caller nor the instance overrides it (line 108); the query alone is tokenized and truncated to that
/// budget, the document alone is tokenized and truncated to the full `max_length` as a loose cap, and the two are
/// merged with `prepare_for_model_compat(..., truncation='only_second', max_length=max_length)` — only the
/// document ever shrinks in that final merge. Matches `.superpowers/sdd/phase-5-facts.md` §2.3 exactly, now with
/// exact line numbers against the real, installed source rather than only the facts file's own excerpt.
///
/// **`default_max_length: 512`** — `BaseReranker.__init__`'s own class-level default (`max_length: int = 512`,
/// unconditional, the same value regardless of checkpoint), confirmed against this checkpoint's own model card:
/// its "Using Huggingface transformers" section calls `tokenizer(pairs, ..., max_length=512)` explicitly. Not
/// `tokenizer_config.json`'s own `model_max_length: 512` (which happens to agree here, but is not what either
/// reference actually reads at call time — `BAAI/bge-reranker-v2-m3`'s own entry needs the same class default
/// despite its tokenizer's own `model_max_length: 8192`, which is the reason this is spelled out per checkpoint
/// rather than inferred from the tokenizer).
///
/// **Neither this checkpoint nor `BAAI/bge-reranker-v2-m3` ships its own modelling code.** A fresh `?blobs=true`
/// file listing in Phase 5a Part 3 (`.superpowers/sdd/evidence/phase-5-scratchpad/p5c/10-both-bge-file-listings.txt`) found
/// only `config.json`, weight files, tokenizer files and (for `-v2-m3`) PNG assets for both — no
/// `modeling_*.py`/`configuration_*.py`, no `auto_map`. Both are plain, standard
/// `transformers.XLMRobertaForSequenceClassification`, unlike `jinaai/jina-reranker-v1-tiny-en` (the deviation
/// Phase 5a Part 2 (`.superpowers/sdd/phase-5a-part-2-report.md`) found).
///
/// **A real reference-generation bug found and fixed in Phase 5a Part 3, distinct from the checkpoint's own
/// activation trap.** `scripts/gen_reference.py`'s first draft of the rerank path read the tokenizer through
/// `AutoTokenizer.from_pretrained(id).backend_tokenizer`, the object Phase 5a Part 2's `bert_pooler` references had
/// been generated through — but for this checkpoint's SentencePiece tokenizer, `AutoTokenizer`'s own fast-tokenizer construction silently
/// rebuilds the pipeline away from the published `tokenizer.json`: it drops a `Replace(" {2,}" -> " ")` normalizer
/// step and adds a `WhitespaceSplit` pre-tokenizer step neither the file nor candding's own Rust
/// `Tokenizer::from_file` ever apply
/// (`.superpowers/sdd/evidence/phase-5-scratchpad/p5c/32-investigate-whitespace-divergence.txt`, a fresh
/// `Tokenizer.from_file(tokenizer.json)` compared field by field against `AutoTokenizer`'s own
/// `.normalizer`/`.pre_tokenizer`). The `whitespace` fixture item collapses to zero real tokens through that
/// rebuilt pipeline and keeps one (id `6`) through the published file, so `query=short, document=whitespace`
/// silently scored the same input as `query=short, document=empty` — caught because
/// `scores_match_the_reference_for_every_pair` failed loudly at pair `[0, 4]` on the first generation attempt
/// (`.superpowers/sdd/evidence/phase-5-scratchpad/p5c/31-golden-bge-reranker-base-cpu-f32.txt`: actual `-7.1351943`
/// vs a reference of `-6.7424684`, the `empty` row's own value) rather than silently comparing the wrong
/// tokenization. Fixed by loading the backend directly from the published file (`tokenizers.Tokenizer.from_file`)
/// for the whole rerank path, never through `AutoTokenizer`; `encode_rerank_scores`'s own doc has the full trace.
///
/// **F32, verified against this exact commit** on both devices this machine has, all 81 pairs, none excluded:
/// worst pair `2.933e-5` on the processor and `2.289e-5` on Metal, under the global `1e-4`.
///
/// **Half precision**, held to twice PyTorch's own worst deviation on the same pairs
/// (`tests/support/rerank/tolerance.rs`). F16: candle's worst pair is `8.535e-1` on the processor and `9.177e-2`
/// on Metal; PyTorch's is `9.671e-2` on the CPU and `2.347e-2` on MPS, a ceiling of `1.934e-1`. F16 is therefore
/// accelerator-only. BF16: candle's worst pair on Metal is `6.504e-1`; PyTorch's is `7.715e-1` on the CPU and
/// `8.770e-1` on MPS, a ceiling of `1.754`. BF16 is therefore verified on Metal, and refused on the processor as
/// it is for every entry. No other entry loses as much to BF16 in either implementation; the shared `5e-1`
/// ceiling this rule replaced had marked it unsupported on every device.
pub(super) const BGE_RERANKER_BASE: RerankEntry = RerankEntry {
  id: "BAAI/bge-reranker-base",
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
  license: "MIT",
  size_gb: 1.11,
  phase: 5,
  weights: WeightsFormat::Safetensors,
  gated: false,
  accel_only_dtypes: &[DType::F16],
  cell_exceptions: &[],
};
