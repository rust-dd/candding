use std::borrow::Cow;

use candle_core::DType;

use crate::models::RerankHead;
use crate::models::Unembedding;
use crate::registry::CellException;
use crate::registry::DtypeSupport;
use crate::registry::Family;
use crate::registry::Support;
use crate::registry::WeightsFormat;
use crate::registry::rerank::RerankInput;
use crate::registry::rerank::entry::RerankEntry;
use crate::rerank::ScoreActivation;
use crate::tokenizer::PromptTemplate;

/// The instruction the Qwen3 rerankers render when a call names none: `config_sentence_transformers.json`'s
/// `prompts.query` under `default_prompt_name: query`, byte-identical across the three sizes, and the fallback the
/// published `chat_template.jinja` itself substitutes for a missing system message.
const DEFAULT_INSTRUCTION: &str =
  "Given a web search query, retrieve relevant passages that answer the query";

/// The Qwen3 rerankers' `LogitScore`, its ids read from `1_LogitScore/config.json`, which the three sizes publish
/// byte-identical: `true_token_id` 9693 ("yes") and `false_token_id` 2152 ("no"). Which matrix the two rows come
/// from differs by size, so each entry states its own `unembedding`.
const fn logit_score(unembedding: Unembedding) -> RerankHead {
  RerankHead::LogitScore {
    true_token_id: 9693,
    false_token_id: 2152,
    unembedding,
  }
}

/// What one size's runs decided: its model-wide statuses `[cpu, metal]` (CUDA untested), its dtype statuses, the
/// dtypes it computes correctly only on an accelerator, and the cells a run decided that the derivation's rules
/// cannot state.
struct Runs {
  devices: [Support; 2],
  dtypes: DtypeSupport,
  accel_only_dtypes: &'static [DType],
  cell_exceptions: &'static [CellException],
}

/// A Qwen3 reranker entry: every size shares the family, the head's token ids, the prompt input, the 8192 default,
/// the activation, the licence and the format, and differs in its id, its size, its unembedding, its default dtype
/// and its runs.
const fn qwen3_reranker(
  id: &'static str,
  size_gb: f32,
  unembedding: Unembedding,
  default_dtype: DType,
  runs: Runs,
) -> RerankEntry {
  let [cpu, metal] = runs.devices;
  RerankEntry {
    id,
    family: Family::Qwen3,
    head: logit_score(unembedding),
    default_max_length: 8192,
    score_activation: ScoreActivation::Identity,
    input: RerankInput::Prompt {
      template: PromptTemplate::Qwen3Reranker,
      default_instruction: Cow::Borrowed(DEFAULT_INSTRUCTION),
    },
    alibi_variant: None,
    position_scheme: None,
    default_dtype,
    cpu,
    metal,
    cuda: Support::Untested,
    dtypes: runs.dtypes,
    license: "Apache-2.0",
    size_gb,
    phase: 5,
    weights: WeightsFormat::Safetensors,
    gated: false,
    accel_only_dtypes: runs.accel_only_dtypes,
    cell_exceptions: runs.cell_exceptions,
  }
}

/// The smallest of the three Qwen3 rerankers, and the first decoder in this catalog: `Qwen3ForCausalLM` over
/// `Family::Qwen3`, the backbone `Qwen/Qwen3-Embedding-0.6B` already runs, scored by the `LogitScore` module its own
/// `modules.json` builds (`.superpowers/sdd/phase-5b-facts.md` §1). Fetched at commit
/// `e61197ed45024b0ed8a2d74b80b4d909f1255473`; `model.safetensors` is 1 191 588 280 bytes of BF16, 310 tensors,
/// none named `lm_head` (facts §7). Licence Apache-2.0 (the model card's front matter), not gated.
///
/// **Head.** `logit_score`'s two ids read two rows of the unembedding matrix. The entry says `Unembedding::Tied`, as
/// `config.json`'s `tie_word_embeddings: true` does, so they are the token embedding table's rows; reading two rows
/// matches the full vocabulary projection within 2.38e-6 over the 81 fixture pairs (facts §7), and the hidden state
/// is the one after the final norm, which `Qwen3Model::forward` returns (facts §8).
///
/// **Score.** `Identity`: `config_sentence_transformers.json` names `torch.nn.modules.linear.Identity`, so the
/// checkpoint's own `CrossEncoder` reports the raw difference in `predict` and `rank` alike (facts §1). The model
/// card's own example reports the sigmoid of it instead, which in bfloat16 is exactly `1.0` for every relevant
/// document; that probability is `ScoreActivation::Sigmoid` of this score.
///
/// **Input.** One prompt from `PromptTemplate::Qwen3Reranker`, tokenized whole by the published `tokenizer.json`
/// with no special tokens: a 39-id prefix, the three slots and a 9-id suffix (facts §2). The default instruction is
/// part of the scored input, and moves a pair's score by up to 3.56 logits when changed (facts §4). A prompt over
/// the maximum keeps its first `max_length - 9` ids and the suffix, the cut both references make (facts §3).
///
/// **`default_max_length: 8192`**, the model card's own `max_length`, not the 40960 `CrossEncoder` takes from
/// `max_position_embeddings`: the two agree on every prompt of 8192 tokens or fewer, every fixture pair among them,
/// and attention memory grows with the square of the length (the Phase 5b design). The builder raises it up to
/// the 40960 position limit on request.
///
/// **F32, verified against this exact commit** on both devices this machine has, all 81 pairs, none excluded:
/// worst pair `8.965e-5` on the processor and `7.248e-5` on Metal, under the global `1e-4`. Both worst pairs have
/// the `long` fixture as the document (`long` against itself, 1949 tokens, and `batch_b` against it, 1042 tokens),
/// and each is the longest row of its batch, so no padding reaches either. For scale, PyTorch's own MPS float32
/// differs from its CPU float32 by up to `6.0e-5` on the same pairs (facts §10).
///
/// **Half precision**, held to twice PyTorch's own worst deviation on the same pairs
/// (`tests/support/rerank/tolerance.rs`). F16: candle's worst pair is `8.200e-1` on the processor and `3.364e-2`
/// on Metal; PyTorch's is `2.687e-2` on the CPU and `3.751e-2` on MPS, a ceiling of `7.501e-2`. F16 is therefore
/// accelerator-only. BF16: candle's worst pair on Metal is `3.969e-1`; PyTorch's is `3.546e-1` on the CPU and
/// `2.866e-1` on MPS, a ceiling of `7.092e-1`. BF16 is therefore verified on Metal, and refused on the processor as
/// it is for every entry.
pub(super) const QWEN3_RERANKER_0_6B: RerankEntry = qwen3_reranker(
  "Qwen/Qwen3-Reranker-0.6B",
  1.19,
  Unembedding::Tied,
  DType::F32,
  Runs {
    devices: [Support::Verified, Support::Verified],
    dtypes: DtypeSupport::verified(),
    accel_only_dtypes: &[DType::F16],
    cell_exceptions: &[],
  },
);

/// The middle Qwen3 reranker: the 0.6B's template, tokenizer, `LogitScore` ids, default instruction and activation,
/// byte for byte (`.superpowers/sdd/phase-5b-facts.md` §11), over a 36-layer Qwen3 of hidden size 2560. Fetched at
/// commit `22e683669bc0f0bd69640a1354a6d0aebcfeede5`: two shards, 8 043 614 960 bytes of BF16, 398 tensors, none named
/// `lm_head`, and `config.json` says `tie_word_embeddings: true`, so the entry says `Unembedding::Tied` and the head
/// reads the token embedding table's rows (facts §7). Licence Apache-2.0, not gated.
///
/// **Default dtype BF16**, as for `Qwen/Qwen3-Embedding-4B`: BF16 on Metal is the configuration its runs verified,
/// at 8.04 GB of weights, and a BF16 default turns into F32 on the processor, where the F32 run is pending.
///
/// **Reference.** A plain F32 load of this checkpoint does not fit the generating machine, so the F32 matrix and
/// every half-precision figure come through accelerate's disk offload (`scripts/rerank/Qwen__Qwen3-Reranker-4B.json`),
/// which on the 0.6B equals the plain load bitwise at F32 on the processor and at F16 and BF16 on both devices; two
/// generations wrote identical fixtures. PyTorch's own worst deviation from its F32 scores is `2.869e-2` on the CPU
/// and `4.148e-2` on MPS at F16, a ceiling of `8.296e-2`, and `1.870e-1` and `1.902e-1` at BF16, a ceiling of
/// `3.803e-1`.
///
/// **F32.** The processor's golden run of the five tests has not run: its 16.1 GB of F32 weights and the attention's
/// score tensors did not fit the machine during Phase 5b Part 3, and the cell stays `Pending` until
/// `.superpowers/sdd/phase-5b-part-3/run-16gb.sh` runs it; the 0.6B's processor worst pair was `8.96e-5` against the
/// global `1e-4`, on its 1949-token prompt. On Metal the same weights did not fit either, so the cell is `Untested`.
///
/// **F16 is unsupported on both devices**, from real runs. On the processor candle's first pair already misses,
/// `scores[0][0]` by `1.515e-1`, and its first query's worst is `3.982e-1`, 9.6 times PyTorch's own deviation. On
/// Metal the first query's `scores[0][3]` misses by `1.458e-1`, 3.5 times PyTorch's, where every other reranker's
/// Metal F16 stays within 1.153 times it. Each module stops at its first pair past the ceiling, so these are the
/// first query's figures, not a worst over all 81.
///
/// **BF16** is verified on Metal: candle's worst pair is `2.596e-1`, 1.365 times PyTorch's own, under the ceiling;
/// 5 of the 324 document pairs leave the reference's order, 2 of them ties, and no query's best document changes.
/// BF16 is refused on the processor, as for every entry.
pub(super) const QWEN3_RERANKER_4B: RerankEntry = qwen3_reranker(
  "Qwen/Qwen3-Reranker-4B",
  8.04,
  Unembedding::Tied,
  DType::BF16,
  Runs {
    devices: [Support::Pending, Support::Verified],
    dtypes: DtypeSupport {
      f32: Support::Untested,
      f16: Support::Unsupported,
      bf16: Support::Verified,
    },
    accel_only_dtypes: &[],
    cell_exceptions: &[],
  },
);
