---
name: porting-embedding-model
description: Use when adding a new model family or a new model id to candding — walks from the Hugging Face repo files to a registered descriptor with passing golden, parity and smoke tests, and lists the numerical pitfalls that break embedding ports.
---

# Porting an embedding model

## Read the repo first

1. `hf download <id> --include "*.json" --include "1_Pooling/*" --dry-run` to see the file list.
2. `config.json`: `model_type`, `hidden_act`, `layer_norm_eps`, `max_position_embeddings`, `type_vocab_size`, `pad_token_id`, `position_embedding_type`, rotary fields.
3. `modules.json`: the sentence-transformers pipeline. `Pooling`, `Dense` and `Normalize` entries decide the post-processing order.
4. `1_Pooling/config.json`: `pooling_mode_cls_token`, `pooling_mode_mean_tokens`, `pooling_mode_lasttoken`.
5. `sentence_bert_config.json`: `max_seq_length` is the descriptor's `default_max_length`; it also carries `do_lower_case`, which sentence-transformers honours and candding does not — note the divergence on the family page pitfalls when it applies.
6. `config_sentence_transformers.json`: `prompts.query` and `prompts.passage` become the descriptor templates; the model card may add an instruction format.
7. `tokenizer_config.json`: padding side, added EOS, chat template for instruct rerankers.

## New family checklist

- `candding/src/models/<family>/config.rs`: serde struct with `#[serde(default)]` for optional fields, `hidden_act: Activation`.
- `embeddings.rs`, `attention.rs`, `layer.rs`, `model.rs`: build from `layers::*`; never copy attention math into the family, call `layers::attention::scaled_dot_product`.
- `model.rs` implements `Encoder` (`forward(&EncoderInput) -> Tensor (batch, seq, hidden)`, `hidden_size`, `max_position_embeddings`).
- Add the `model_type` arm in `models::load_encoder`.
- Weight prefix: try the bare names first, then the HF prefix (`bert.`, `roberta.`, `model.`) with `vb.contains_tensor`.
- Add `Family::<Name>` and entries in `candding/src/registry/<family>.rs`.
- New entries start with `cpu`, `metal` and every dtype `Support::Pending`; the commit that lands a passing golden run flips them, and `just docs-models` regenerates the table in the same commit.
- `just fetch <id>`, `just golden <id>`, add `golden_dense!` line, run `cargo test -p candding --features model-tests --test golden_<family> <module>`.
- Run parity on Metal: `cargo test -p candding --features metal,model-tests --test parity`.
- Set `metal`/`cuda` support in the registry entry to what parity proved; run `just docs-models` so the README table and `website/public/models.json` regenerate.
- Write or update `website/content/docs/models/<family>.mdx` (see `docs-writing`) and run `just docs-check`.

## Pitfalls that produce plausible but wrong vectors

- GELU: HF `gelu` is erf-based (`Tensor::gelu_erf`); `gelu_new` and `gelu_pytorch_tanh` are the tanh approximation (`Tensor::gelu`).
- LayerNorm epsilon: BERT 1e-12, RoBERTa 1e-5, ModernBERT 1e-5, RMSNorm models 1e-6. Read it from config, never hardcode.
- A family with LayerNorm rather than RMSNorm loads it through `crate::layers::layer_norm::LayerNorm`, never `candle_nn::layer_norm` directly: candle's fused Metal kernel casts the mean and the variance back to the input dtype before normalizing, which rounds a BF16 subtraction against itself on every call, and the wrapper upcasts to F32 for the statistics and casts only the result back.
- RoBERTa, XLM-R and MPNet position ids start at `padding_idx + 1 = 2`, computed from the attention mask, not from `arange`.
- Token type ids: BERT adds `token_type_embeddings[0]`; skipping it shifts every hidden state.
- Right padding with last-token pooling: index `length - 1` from the attention mask; never assume the last column.
- Additive mask: use the dtype minimum (`f32::MIN`, `-65504` for F16), not `-inf`, and add it after scaling scores.
- Attention scale is `1 / sqrt(head_dim)`, applied to `q k^T` before the mask.
- ALiBi (JinaBERT) is `-slope_h * |i - j|` at `(1, heads, seq, seq)`, computed per forward rather than learned, symmetric rather than causal-shaped, and added after the scale at the point the padding floor is added, so it travels inside the `AttentionMask` value. The slopes are `2^(-8(i+1)/n)` for a power-of-two head count and, for any other, that sequence at `c = 2^floor(log2 n)` followed by every second entry of the sequence at `2c`, which makes them non-monotonic in head order. Measured against the real weights: dropping the term costs cosine 0.9423 on `small-en` and 0.9353 on `base-en`, signing the distance 0.8166 and 0.7681, and reversing the head order 0.5025 and 0.9023. The three slope-branch mistakes — the naive `2^-(i+1)` sequence, the power-of-two branch forced on a head count that is not one, the heads sorted into descending order — cost `small-en` exactly nothing, because all three are no-ops at its eight heads; they cost `base-en` 0.9855, 0.9468 and 0.9044, so a family verified on the small model alone would ship all three, and the head count belongs in a unit sweep rather than in a checkpoint. Do not cache the tensor: the reference allocates `(1, 12, 8192, 8192)` eagerly, which is 3.2 GB before a token is embedded.
- RoPE: read `rope_theta`, `rope_scaling` and local/global theta pairs (ModernBERT, Gemma3); apply to q and k after the head split, in F32.
- Dense modules apply after pooling and before normalization, in `modules.json` order; activation is usually `Tanh` or `Identity`.
- LayerNorm after pooling runs after Dense modules and before Matryoshka truncation, when the descriptor sets `layer_norm_after_pooling`: no learned weight or bias, just centering and scaling by the row's own mean and standard deviation.
- Matryoshka truncation happens after Dense modules and before normalization; re-normalize after truncating.
- Templates: query and passage prefixes are part of the model; a missing `query: ` for e5 costs several MTEB points while still producing unit vectors.
- Tokenizer truncation counts special tokens; set `max_length` to the total, the tokenizers crate reserves room for `[CLS]` and `[SEP]`.
- EOS for decoder embedders (Qwen3): the tokenizer post-processor appends it; verify with `token_count` on a short string.
- Mean pooling divides by the mask sum clamped at 1e-9, in the hidden dtype.
- Qwen3-Embedding's query prompt is `Instruct: {instruction}\nQuery:{text}` with no space after `Query:`.
- Per-head q/k RMSNorm (Qwen3, Gemma3) runs over the head size after the projection and before RoPE.
- GQA: the matmul path tiles kv heads with `repeat_kv`; Metal's kernel takes them untiled.
- Load weights through `weights::var_builder`, never `VarBuilder::from_mmaped_safetensors`: on Metal the device-side cast keeps both copies resident and large models silently return zeros.
- Gemma3 norms multiply by `1 + w` (`RmsNormStyle::OnePlusScale`); the embedding is scaled by sqrt(hidden) in the model dtype; local and global layers use different rotary bases; the sliding window is exclusive (`|i - j| < window`) and bidirectional; the attention scale is `query_pre_attn_scalar^-0.5`.
- Dense modules run after pooling and before Matryoshka truncation on the F32 pooled vector; the registry entry's `dense_dirs` must match `modules.json`.
- transformers halves a Gemma3 sliding window and adds one when the attention is bidirectional, so a checkpoint's 512 is a band of 257 (`Gemma3Config::attention_window`).
- Before claiming a half dtype works, check the model's peak activation against the format's range: a model whose residual stream approaches 65 504 cannot run in F16 at all.
- A repository's `model_type` decides its family, never its name: `intfloat/multilingual-e5-small` is `"model_type": "bert"` and runs on the BERT family, while its three siblings are `xlm-roberta`.
- XLM-RoBERTa's `max_position_embeddings` counts the rows the numbering skips, so the sequence limit is `max_position_embeddings - pad_token_id - 1` (514 means 512, 8194 means 8192); `Encoder::max_position_embeddings` must return the limit, or a caller's `max_length` indexes past the table.
- A one-row token type table is not a zero table: XLM-RoBERTa's `type_vocab_size` is 1 and row 0 has an L2 norm around 0.5, and a constant added before a LayerNorm moves the normalized output.
- A repository can publish no safetensors at all (`BAAI/bge-m3`): mark `WeightsFormat::Pickle` on the entry so the fetch adds `pytorch_model.bin`, and load through `weights::var_builder`, which casts on the CPU; `VarBuilder::from_pth` casts on the device.
- An additive attention term (MPNet's learned relative position bias, JinaBERT's computed ALiBi) is added after the scale, at the same point and with the same arithmetic as the padding mask, so it belongs inside the `AttentionMask` value rather than inside the family's attention block; `layers::attention` then needs no change. Adding it before the scale divides it by `sqrt(head_dim)` along with the scores, an eightfold shrink at a head size of 64, and costs cosine 0.7056 against the reference; dropping it costs 0.6449; transposing it costs 0.5371.
- A relative position bucket table is bidirectional, not signed: MPNet's 32 buckets are a past half from 0 and a future half from 16, bucket 16 is unreachable and its checkpoint row is untrained, and the diagonal is bucket 0. Pin the whole table in a unit test and assert that bucket 16 never appears; a sign error reads the untrained row for every self-attention score.
- A config field and the reference's own default argument are not the same number. MPNet sizes its bias table from `relative_attention_num_buckets` and buckets with `relative_position_bucket`'s defaults of 32 and 128, which `compute_position_bias` never overrides; refuse any other value at load rather than disagreeing with the reference silently.
- Two families can differ only inside attention: MPNet reads `attention.attn.{q,k,v,o}` and `attention.LayerNorm` where BERT reads `attention.self.{query,key,value}`, `attention.output.dense` and `attention.output.LayerNorm`, with an identical feed-forward half. Different weight names or a different attention mechanism means the family gets its own blocks; a scalar rule alone does not.
- A config with no `type_vocab_size` has no token-type table, and reusing a config struct that defaults the field to 2 invents one. MPNet's embedding is `LayerNorm(word + position)` and nothing else.
- A repository's `model_type` decides its family in both directions: `intfloat/multilingual-e5-small` is named like an e5 and is a BERT, and `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` is named like an MPNet and is an XLM-RoBERTa.
- A family whose `model_type` collides with an existing family must be told apart by another config field before either dispatch point sees it. All six jina-embeddings-v2 repositories say `bert`; the resolution lives in one function whose result feeds both `Family::from_model_type` and `load_encoder`, because two match statements that must agree is how a dispatch goes stale. The loud failure is a missing position table; the silent one is a registry entry naming the wrong family while every test passes.
- A block shape can be visible only in the safetensors header. Two of the six jina checkpoints add per-layer tensors their siblings lack while their configs differ only in which implementation repository `auto_map` names, so probe the header with `contains_tensor` and never follow `auto_map`. A probe that wrongly says present fails the load loudly on a missing tensor; one that wrongly says absent is silent only where the shape adds tensors without renaming any: dropping JinaBERT's QK norms leaves every shape agreeing and every vector finite, while dropping its split-norm marker asks for feed-forward tensors that checkpoint does not carry and fails at the load. How much the silent case costs has not been measured.
- A gated feed-forward's activation may come from a field other than `hidden_act`, and its gated half is not always the first. JinaBERT reads `feed_forward_type`, whose other accepted value `reglu` would build a ReLU gate over the same tensors; five of its checkpoints gate `up[..., :I]` and one gates `up[..., I:]`, a two-character difference worth cosine 0.6814 on `small-en` and 0.5396 on `base-en`. Refuse the unsupported value at load rather than reading `hidden_act` and being right by accident. Where the block's residual lives costs more still: hoisting the feed-forward's own `layernorm(h + x)` out into the layer measures 0.7169 and 0.3801, the most expensive silent error this family has, worse than dropping ALiBi altogether.
- A reference implementation can degrade silently. When a repository's remote code cannot be imported, sentence-transformers builds the stock architecture the config names with every missing tensor randomly initialized and encodes finite vectors from it — twenty-five such tensors for a four-layer checkpoint, measured on both 5.1.2 and 6.0.1, and six per layer plus the position table for any other. Assert the loaded class after the load, and pin the modelling repository's revision as `code_revision` so the reference is reproducible.
- NomicBERT's fused `Wqkv.weight [2304, 768]` stacks query, key and value in that row order (`0..768`, `768..1536`, `1536..2304`), matching the reference's own `rearrange("... (three h d) -> ... three h d")` with `three` outermost; reading it as `(heads, three, head_dim)` instead produces a same-shaped tensor whose every head's query, key and value are each a mixture of the real ones, still finite throughout.
- A model card can prescribe a post-processing step its own `modules.json` never declares: `nomic-embed-text-v1.5`'s card applies a LayerNorm (no affine, eps 1e-5) between mean pooling and Matryoshka truncation that neither `modules.json` nor `1_Pooling/config.json` mentions; read the card's own `encode()` snippet, not only the repository's declared pipeline, and put the step in the descriptor (`layer_norm_after_pooling`) where both the Rust pipeline and `gen_reference.py` read it.
- Dynamic-NTK rotary scaling is batch-dependent and the reference caches per call: past the trained length, the rescaled base depends on the longest sequence in the current batch, so the same input can pick up a different rotary table depending on what it is padded alongside; the reference's own cache only grows and never shrinks, where candding rebuilds a fresh table on every call past the trained length. No fixture in the golden suite reaches past the trained length; the one measurement made there was on the Snowflake checkpoint alone, at 3026 tokens embedded by itself on CPU in F32 — cosine 1.000000 against a reference computed with the same rescaling, 0.539593 against one computed with it forced off.
