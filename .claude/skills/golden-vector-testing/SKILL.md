---
name: golden-vector-testing
description: Use when generating, regenerating or debugging golden reference embeddings for a candding model — covers the fixture layout, the Python generator, tolerance policy, and how to bisect a mismatch layer by layer.
---

# Golden vector testing

## Fixture layout

- `candding/tests/fixtures/inputs.json`: shared inputs, one row per item, order is significant.
- `candding/tests/fixtures/stsb_mini.json`: 20 STS-B pairs with gold scores in [0, 1].
- `candding/tests/fixtures/<org>__<name>/reference.safetensors`: tensors `raw`, `query`, `passage` as F32 `[n_inputs, dim]`.
- `candding/tests/fixtures/<org>__<name>/meta.json`: model id, revision, pooling, normalize, dim, max length, `dtype`, library versions, `sts_spearman`, `commit`, `device`, `empty_tokens`, `long_tokens`, and `tokenizer_normalizer_differed` / `tokenizer_pre_tokenizer_differed`, which say whether sentence-transformers' rebuilt tokenizer differed from the published `tokenizer.json` at that stage and so whether these vectors depend on the generator pinning it back. Fixtures written before the generator measured that carry `tokenizer_pinned: true` instead, which recorded only that a pin ran; every reader treats both new fields as optional.

## Generate

```bash
just fetch BAAI/bge-small-en-v1.5
just golden BAAI/bge-small-en-v1.5
just golden Qwen/Qwen3-Embedding-8B bfloat16 mps
```

`just golden` runs `candding describe <id> --json` to get the descriptor and then `uv run --project scripts scripts/gen_reference.py --descriptor <file>`. The generator uses sentence-transformers on CPU in F32 with `max_seq_length` from the descriptor and the same templates the Rust side applies. `--dtype bfloat16` exists for models whose fp32 weights do not fit the reference machine; the meta.json records it and the Rust suite then applies the half-precision column to that model's runs. Regenerate only when the descriptor changes; commit the new fixture with the change that required it. The generator forces `model_kwargs={"dtype": torch.float32}` because several phase-0 repos declare `torch_dtype: float16` in `config.json`, and sentence-transformers would otherwise compute the whole forward pass in fp16. sentence-transformers reads `sentence_bert_config.json`; when it says `do_lower_case: true` (all four bge repositories do) it rebuilds the tokenizer with a `Lowercase` normalizer even though `tokenizer.json` and `tokenizer_config.json` say lowercase is off. candding, FlagEmbedding, fastembed and text-embeddings-inference replay `tokenizer.json`, so the generator pins the runtime tokenizer to the published file and candding intentionally diverges from sentence-transformers where the two disagree. The pin covers the normalizer and the pre-tokenizer, because both are rebuilt: the normalizer gains `Lowercase` for the bge repositories, which is why candding differs on capitalized Latin text for `BAAI/bge-small-zh-v1.5`, and the pre-tokenizer gains a `WhitespaceSplit` in front of `Metaspace` for `intfloat/multilingual-e5-small` and `BAAI/bge-m3`, whose published files declare a bare `Metaspace`, which is why candding differs for both on any input whose normalized form ends in whitespace. A sweep of the catalog ids registered when it ran found those three and nothing else; the three Qwen3-Embedding repositories differ in `ByteLevel(trim_offsets)`, which moves offsets rather than token ids and leaves their references untouched. Do not trust that count as the catalog grows: every fixture generated since Phase 2c records its own two flags in `meta.json`, so a model's own fixture answers this for it. The four multilingual `jinaai/jina-embeddings-v2-*` repositories are the case where a rebuild looks certain and does not happen: `base-de`, `base-zh`, `base-es` and `base-code` name `RobertaTokenizer` in `tokenizer_config.json` and publish `vocab.json`, which is the shape a rebuild would be assembled from, and sentence-transformers instantiates `RobertaTokenizerFast` from the published file instead, so both stages match it and all six jina fixtures record `False`. (`small-en` and `base-en` name `BertTokenizer` over a `vocab.txt` and never looked like a rebuild.) Predicting a divergence from a repository's file list is not the same as measuring one; read the pin line.

The pin reaches the tokenizer object and nothing else the pipeline does to a text first. sentence-transformers 5.x strips every input in `Transformer.tokenize` and 6.x does not, which silently changed one reference before `assert_pipeline_tokenizes_like_the_published_file` was added; that guard now compares every fixture text's ids through the pipeline against a fresh read of the published file, and it fails before any encode. Nine of the 29 catalog tokenizers keep a whitespace-only input as tokens, so this is not a rare shape: the three jina byte-level BPEs, `google/embeddinggemma-300m`, the three Qwen3-Embedding sizes, `intfloat/multilingual-e5-small` and `BAAI/bge-m3`. Check a new model's pin line in the generator's output rather than assuming: it prints whether the runtime differed for each stage.

## Tolerances

| Check | F32 on CPU | F32 on Metal or CUDA | F16, any device | BF16, any device |
|---|---|---|---|---|
| cosine to the reference | ≥ 0.9999 | ≥ 0.999 | ≥ 0.998 | ≥ 0.995 |
| max abs difference after normalizing both | ≤ 1e-4 | ≤ 1e-2 | ≤ 5e-2 | ≤ 5e-2 |
| single versus batched | ≤ 1e-5 | ≤ 1e-3 | ≤ 5e-3 | ≤ 5e-3 |
| unit norm | 1e-5 | 1e-3 | 1e-3 | 1e-3 |
| STS-B Spearman | ≥ reference − 0.02 | ≥ reference − 0.05 | ≥ reference − 0.05 | ≥ reference − 0.05 |

A BF16 model always uses the BF16 column; every other half-precision run (F16 on any device, or an F32 model against a BF16 reference) uses the F16 column; `tolerance_for_dtype` picks it from the resolved dtype and the reference dtype. Both max-abs ceilings are 5e-2. The F16 column's 0.998 floor is calibrated against sentence-transformers' own bf16 deviation from fp32 (1.81e-2 on Qwen3-Embedding-0.6B's worst fixture); the reference implementation cannot hold that floor in BF16 (its own bf16 runs of BAAI/bge-large-en-v1.5 and mixedbread-ai/mxbai-embed-large-v1 land at cosine 0.996767 and 0.997061), so the BF16 column's floor is set at 0.995 instead, where the reference itself lands rather than where a failing port needs it to be. F16 is verified on the accelerator only for Qwen3-Embedding, whose longer dot products drift past the column on CPU; the BERT family's shorter sequences keep the same CPU accumulation inside it, so its F16 is verified on CPU too.

Never loosen a tolerance to make a test pass. A cosine of 0.99 is a bug, not noise.

## Naming a test in CI

A `cargo test` filter that names a module with `::` must be quoted in `.github/workflows/ci.yml`. YAML reads `foo::` as a mapping key, the workflow fails to parse, and the run reports a failure with zero jobs and no log, which looks nothing like a test failure. This has now bitten twice, on `qwen3_0_6b::` and on `multilingual_e5_small::`.

## When a golden test fails

1. Check the tokenizer first: `candding embed <id> --count "text"` must match `len(tokenizer(text).input_ids)` in Python — compare against `tokenizers.Tokenizer.from_file(tokenizer.json)`, not against the transformers runtime tokenizer, which can silently apply extra normalization the published file does not declare.
2. Check pooling and normalization flags in the descriptor against `1_Pooling/config.json` and `modules.json`.
3. Bisect layers: `uv run --project scripts scripts/layer_dump.py --model <id> --text "<short input>"` writes `hidden_<i>` tensors; temporarily log the same tensors from the Rust encoder loop and compare the first layer that diverges. Embedding-layer mismatch means position or token type ids; a first-layer mismatch means attention mask, scale or GELU; later drift means LayerNorm epsilon or dtype.
4. Compare on CPU F32 before touching Metal or CUDA.
5. Remove any temporary logging before committing.
6. For a half-precision miss, run the F32 module first; if F32 passes, the miss is precision, not a port error: record cosine and max-abs and mark the dtype `Unsupported` in the registry.
7. A family whose references are per model id must not share a reference between siblings: the multilingual-e5 models and bge-m3 ship three distinct `tokenizer.json` files and their whitespace fixture disagrees by one token.
