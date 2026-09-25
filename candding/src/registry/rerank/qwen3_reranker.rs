use std::borrow::Cow;

use candle_core::DType;

use crate::models::RerankHead;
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

/// The Qwen3 rerankers' `LogitScore`, read from `1_LogitScore/config.json`, which the three sizes publish
/// byte-identical: `true_token_id` 9693 ("yes") and `false_token_id` 2152 ("no").
const LOGIT_SCORE: RerankHead = RerankHead::LogitScore {
  true_token_id: 9693,
  false_token_id: 2152,
};

/// The smallest of the three Qwen3 rerankers, and the first decoder in this catalog: `Qwen3ForCausalLM` over
/// `Family::Qwen3`, the backbone `Qwen/Qwen3-Embedding-0.6B` already runs, scored by the `LogitScore` module its own
/// `modules.json` builds (`.superpowers/sdd/phase-5b-facts.md` §1). Fetched at commit
/// `e61197ed45024b0ed8a2d74b80b4d909f1255473`; `model.safetensors` is 1 191 588 280 bytes of BF16, 310 tensors,
/// none named `lm_head` (facts §7). Licence Apache-2.0 (the model card's front matter), not gated.
///
/// **Head.** `LOGIT_SCORE`'s two ids read two rows of the unembedding matrix. `config.json` says
/// `tie_word_embeddings: true`, so they are the token embedding table's rows; reading two rows matches the full
/// vocabulary projection within 2.38e-6 over the 81 fixture pairs (facts §7), and the hidden state is the one after
/// the final norm, which `Qwen3Model::forward` returns (facts §8).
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
pub(super) const QWEN3_RERANKER_0_6B: RerankEntry = RerankEntry {
  id: "Qwen/Qwen3-Reranker-0.6B",
  family: Family::Qwen3,
  head: LOGIT_SCORE,
  default_max_length: 8192,
  score_activation: ScoreActivation::Identity,
  input: RerankInput::Prompt {
    template: PromptTemplate::Qwen3Reranker,
    default_instruction: Cow::Borrowed(DEFAULT_INSTRUCTION),
  },
  alibi_variant: None,
  default_dtype: DType::F32,
  cpu: Support::Verified,
  metal: Support::Verified,
  cuda: Support::Untested,
  dtypes: DtypeSupport::verified(),
  license: "Apache-2.0",
  size_gb: 1.19,
  phase: 5,
  weights: WeightsFormat::Safetensors,
  gated: false,
  accel_only_dtypes: &[DType::F16],
};
