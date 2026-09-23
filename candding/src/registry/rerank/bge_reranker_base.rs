use candle_core::DType;

use crate::models::RerankHead;
use crate::registry::DtypeSupport;
use crate::registry::Family;
use crate::registry::Support;
use crate::registry::WeightsFormat;
use crate::registry::rerank::entry::RerankEntry;
use crate::rerank::ScoreActivation;
use crate::tokenizer::PairTruncationPolicy;

/// The first of this part's two `RerankHead::RobertaClassificationHead` entries — plain `xlm-roberta-base` scale
/// over `Family::XlmRoberta`, already shipped (`.superpowers/sdd/phase-5-facts.md` §2.1: `_name_or_path:
/// "xlm-roberta-base"`, `hidden_size: 768`, `num_hidden_layers: 12`).
///
/// **`score_activation: Identity`** — resolved this part from the installed `FlagEmbedding==1.4.2`'s own source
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
/// **`pair_truncation: PreserveQueryToThreeQuarters`** — read from the same installed `FlagEmbedding` source,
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
/// file listing this part (`.../scratchpad/p5c/10-both-bge-file-listings.txt`) found only `config.json`, weight
/// files, tokenizer files and (for `-v2-m3`) PNG assets for both — no `modeling_*.py`/`configuration_*.py`, no
/// `auto_map`. Both are plain, standard `transformers.XLMRobertaForSequenceClassification`, unlike
/// `jinaai/jina-reranker-v1-tiny-en` (Part 2's own found deviation).
///
/// **A real reference-generation bug found and fixed this part, distinct from the checkpoint's own activation
/// trap.** `scripts/gen_reference.py`'s first draft of the rerank path read the tokenizer through
/// `AutoTokenizer.from_pretrained(id).backend_tokenizer`, the same object Part 2's own `bert_pooler` references
/// use — but for this checkpoint's SentencePiece tokenizer, `AutoTokenizer`'s own fast-tokenizer construction
/// silently rebuilds the pipeline away from the published `tokenizer.json`: it drops a `Replace(" {2,}" -> " ")`
/// normalizer step and adds a `WhitespaceSplit` pre-tokenizer step neither the file nor candding's own Rust
/// `Tokenizer::from_file` ever apply (`.../scratchpad/p5c/32-investigate-whitespace-divergence.txt`, a fresh
/// `Tokenizer.from_file(tokenizer.json)` compared field by field against `AutoTokenizer`'s own
/// `.normalizer`/`.pre_tokenizer`). The `whitespace` fixture item collapses to zero real tokens through that
/// rebuilt pipeline and keeps one (id `6`) through the published file, so `query=short, document=whitespace`
/// silently scored the same input as `query=short, document=empty` — caught because
/// `scores_match_the_reference_for_every_pair` failed loudly at pair `[0, 4]` on the first generation attempt
/// (`.../scratchpad/p5c/31-golden-bge-reranker-base-cpu-f32.txt`: actual `-7.1351943` vs a reference of
/// `-6.7424684`, the `empty` row's own value) rather than silently comparing the wrong tokenization. Fixed by
/// loading the backend directly from the published file (`tokenizers.Tokenizer.from_file`) for the whole rerank
/// path, never through `AutoTokenizer`; `encode_rerank_scores`'s own doc has the full trace.
///
/// **Verified on 2026-09-23 against this exact commit**, every dtype passing or correctly refusing its golden
/// suite (81 pairs, none excluded) on both devices this machine has: `cargo test -p candding --features
/// model-tests --test golden_rerank -- bge_reranker_base:: bge_reranker_base_f16:: bge_reranker_base_bf16::
/// --test-threads=1` (CPU: F32 4/4 real forward passes; F16 1/1 refused, accelerator-only, see below; BF16 1/1
/// refused, candle has no CPU BF16 matmul, the same refusal every catalog entry gets — 135.04s total, dominated
/// by F32's own real compute), `CANDDING_TEST_DEVICE=auto cargo test -p candding --features metal,model-tests
/// --test golden_rerank -- bge_reranker_base:: bge_reranker_base_f16:: bge_reranker_base_bf16::
/// --test-threads=1` (Metal: F32 4/4 and F16 1/1 both real forward passes; BF16 1/1 refused, checked and found
/// not to work, see below — 10.05s total). Six modules, five real forward passes and one CPU-universal refusal
/// on CPU (F32 ×4, F16 refused, BF16 refused); on Metal, five real forward passes and one checked-and-refused
/// BF16 — the identical compute-versus-refusal shape `MS_MARCO_MINILM_L6_V2`'s own doc names for the same
/// combination, with one extra refusal (F16 accelerator-only) this checkpoint adds on top.
///
/// Worst measured deviation across all 81 pairs at F32: `2.9325485e-5` on CPU (pair `[3, 6]`, `empty`/`batch_a`),
/// `2.2888184e-5` on Metal (pair `[1, 0]`, `long`/`short`) — the same "effectively exact" regime `ms-marco` and
/// `jina-reranker-v1-tiny-en` both land in.
///
/// **`accel_only_dtypes: &[F16]` — F16 misses tolerance on CPU and passes on Metal, measured, not assumed.**
/// CPU: worst pair `[1, 2]` (`long`/`multilingual`), actual `2.4140625` vs expected `1.5605786`, diff `0.853` —
/// over even `RerankTolerance::HALF`'s `0.5` ceiling
/// (`.../scratchpad/p5c/39-worst-pair-f16-cpu.txt`). Metal: the same suite passes clean
/// (`.../scratchpad/p5c/38-golden-bge-reranker-base-metal-all.txt`). `.claude/skills/golden-vector-testing/
/// SKILL.md`'s own rule applies directly: F32 passing and F16 missing means precision, not a port error; the
/// same mechanism already documented for `Qwen/Qwen3-Embedding`'s own CPU F16 miss ("longer dot products drift
/// past the column on CPU") plausibly explains this checkpoint too — `PreserveQueryToThreeQuarters` keeps many
/// more of these 81 pairs near the full 512-token budget than `ms-marco`/`jina-reranker-v1-tiny-en`'s own
/// `LongestFirst` fixtures ever reach, so there are more accumulation steps for candle's CPU F16 matmul (which
/// accumulates in F16 itself) to drift across. `jinaai/jina-embeddings-v2-base-de`/`-base-zh` already carry this
/// exact field for the same reason, at a different failure shape (all-NaN there; finite-but-inaccurate here).
///
/// **`dtypes.bf16: Unsupported` — BF16 misses tolerance wherever it can compute, not only on CPU.** CPU BF16 is
/// refused before any forward pass (candle's own CPU BF16 matmul limitation, unconditional for every catalog
/// entry). Metal BF16 genuinely computes and misses, measured directly with the builder before this field was
/// set (bypassing the registry's own then-`Pending` status, which did not yet refuse anything): worst pair
/// `[1, 2]` (the same pair F16-CPU misses on), actual `0.91015625` vs expected `1.5605786`, diff `0.650`, over
/// `RerankTolerance::BF16`'s `0.5` ceiling (`.../scratchpad/p5c/40-worst-pair-bf16-metal.txt`). No device
/// computes this checkpoint's BF16 output within tolerance, so this is `Unsupported` rather than
/// `accel_only_dtypes` — with this field set, the golden suite's own `bge_reranker_base_bf16::` module now
/// refuses on Metal too, the same shape `registry::multi_vector::BGE_M3`'s own ColBERT head already carries for
/// the identical reason ("this head's own numbers missed both, so this is `Unsupported` everywhere rather than
/// `accel_only_dtypes`").
pub(super) const BGE_RERANKER_BASE: RerankEntry = RerankEntry {
  id: "BAAI/bge-reranker-base",
  family: Family::XlmRoberta,
  head: RerankHead::RobertaClassificationHead,
  default_max_length: 512,
  score_activation: ScoreActivation::Identity,
  pair_truncation: PairTruncationPolicy::PreserveQueryToThreeQuarters,
  alibi_variant: None,
  cpu: Support::Verified,
  metal: Support::Verified,
  cuda: Support::Untested,
  dtypes: DtypeSupport {
    f32: Support::Verified,
    f16: Support::Verified,
    bf16: Support::Unsupported,
  },
  license: "MIT",
  size_gb: 1.11,
  phase: 5,
  weights: WeightsFormat::Safetensors,
  gated: false,
  accel_only_dtypes: &[DType::F16],
};
