---
name: golden-vector-testing
description: Use when generating, regenerating or debugging golden reference embeddings for a candding model — covers the fixture layout, the Python generator, tolerance policy, and how to bisect a mismatch layer by layer.
---

# Golden vector testing

## Fixture layout

- `candding/tests/fixtures/inputs.json`: shared inputs, one row per item, order is significant.
- `candding/tests/fixtures/stsb_mini.json`: 20 STS-B pairs with gold scores in [0, 1].
- `candding/tests/fixtures/<org>__<name>/reference.safetensors`: tensors `raw`, `query`, `passage` as F32 `[n_inputs, dim]`.
- `candding/tests/fixtures/<org>__<name>/meta.json`: model id, revision, pooling, normalize, dim, max length, `dtype`, `tokenizer_pinned`, library versions, `sts_spearman`.

## Generate

```bash
just fetch BAAI/bge-small-en-v1.5
just golden BAAI/bge-small-en-v1.5
```

`just golden` runs `candding describe <id> --json` to get the descriptor and then `uv run --project scripts scripts/gen_reference.py --descriptor <file>`. The generator uses sentence-transformers on CPU in F32 with `max_seq_length` from the descriptor and the same templates the Rust side applies. Regenerate only when the descriptor changes; commit the new fixture with the change that required it. The generator forces `model_kwargs={"dtype": torch.float32}` because several phase-0 repos declare `torch_dtype: float16` in `config.json`, and sentence-transformers would otherwise compute the whole forward pass in fp16. sentence-transformers reads `sentence_bert_config.json`; when it says `do_lower_case: true` (all four bge repositories do) it rebuilds the tokenizer with a `Lowercase` normalizer even though `tokenizer.json` and `tokenizer_config.json` say lowercase is off. candding, FlagEmbedding, fastembed and text-embeddings-inference replay `tokenizer.json`, so the generator pins the normalizer to the published file and candding intentionally diverges from sentence-transformers for capitalized Latin text on `BAAI/bge-small-zh-v1.5`.

## Tolerances

| Check | F32 CPU | F16/BF16 or GPU |
|---|---|---|
| cosine to reference | ≥ 0.9999 | ≥ 0.999 |
| max abs diff after L2 normalizing both | ≤ 1e-4 | ≤ 1e-2 |
| single vs batched | ≤ 1e-5 | ≤ 1e-3 |
| unit norm | 1e-5 | 1e-3 |
| STS-B mini Spearman | ≥ reference − 0.02 | ≥ reference − 0.05 |

Never loosen a tolerance to make a test pass. A cosine of 0.99 is a bug, not noise.

## When a golden test fails

1. Check the tokenizer first: `candding embed <id> --count "text"` must match `len(tokenizer(text).input_ids)` in Python — compare against `tokenizers.Tokenizer.from_file(tokenizer.json)`, not against the transformers runtime tokenizer, which can silently apply extra normalization the published file does not declare.
2. Check pooling and normalization flags in the descriptor against `1_Pooling/config.json` and `modules.json`.
3. Bisect layers: `uv run --project scripts scripts/layer_dump.py --model <id> --text "<short input>"` writes `hidden_<i>` tensors; temporarily log the same tensors from the Rust encoder loop and compare the first layer that diverges. Embedding-layer mismatch means position or token type ids; a first-layer mismatch means attention mask, scale or GELU; later drift means LayerNorm epsilon or dtype.
4. Compare on CPU F32 before touching Metal or CUDA.
5. Remove any temporary logging before committing.
