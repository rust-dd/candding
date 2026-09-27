#!/usr/bin/env python3
"""Write the windows `tokenizer::tests::windows` compares `WindowedTokenizer` against.

Every case runs `reranker_tokenize_preproc`, the function `jinaai/jina-reranker-v2-base-multilingual`'s own `rerank`
cuts a long document with, imported from the checkpoint's remote code at its pinned commit without loading any
weights. It runs on `tiny_tokenizer_double_separator.json`, whose pair template is the XLM-RoBERTa one the checkpoint
publishes (`[CLS] a [SEP] [SEP] b [SEP]`), wrapped as a fast tokenizer with the checkpoint's own `model_input_names`,
so the reference builds no token type ids, as it builds none for the real checkpoint. The budgets run from a few
tokens, where the overlap is clamped to a quarter of the budget, to the checkpoint's own maximum length, query cap and
overlap; the documents run from empty to several windows, at and one past each boundary where a window is added.
Each case records the query's own ids beside its windows, the query encoded alone the way the reference encodes it.
Run in `scripts/remote-code`, the only project whose transformers imports the checkpoint's code."""

import hashlib
import inspect
import json
import random
import sys
from importlib import metadata
from pathlib import Path

from transformers import PreTrainedTokenizerFast
from transformers.dynamic_module_utils import get_class_from_dynamic_module

FIXTURES = Path(__file__).resolve().parent.parent / "candding" / "tests" / "fixtures"
OUT = FIXTURES / "windowed_pairs.json"
TOKENIZER = "tiny_tokenizer_double_separator.json"
MODEL = "jinaai/jina-reranker-v2-base-multilingual"
COMMIT = "9cfeff2df7d40d1b78e75e5e9cebec92a99813c9"
# Every word the tiny vocabulary encodes to exactly one id, so a document of n words is n tokens.
WORDS = ["hello", "world", "the", "cat", "sat", "on", "mat", "a", "b", "c", "d"]
# (max_length, query cap, overlap, query words); the checkpoint's own `rerank` asserts max_length >= 2 * query cap.
CONFIGS = [
    (12, 6, 2, 2),
    (16, 8, 1, 2),
    (20, 8, 3, 3),
    (24, 10, 0, 2),
    (16, 6, 2, 10),
    (8, 4, 5, 3),
    (1024, 512, 80, 3),
    (1024, 512, 80, 520),
]


def words(n: int, seed: int) -> str:
    """`n` one-id words in a seeded order, so no two windows of a long document hold the same ids by accident."""
    rng = random.Random(seed)
    return " ".join(rng.choice(WORDS) for _ in range(n))


def reference_preproc():
    """The checkpoint's own `reranker_tokenize_preproc` and the sha256 of its source, from the pinned commit."""
    cls = get_class_from_dynamic_module(
        "modeling_xlm_roberta.XLMRobertaForSequenceClassification", MODEL, revision=COMMIT, code_revision=COMMIT
    )
    module = sys.modules[cls.__module__]
    assert COMMIT in cls.__module__, cls.__module__
    source = inspect.getsource(module.reranker_tokenize_preproc)
    return module.reranker_tokenize_preproc, hashlib.sha256(source.encode()).hexdigest()


def documents(budget: int, overlap: int, seed: int) -> list[str]:
    """Empty and whitespace-only documents, then documents one short of, at and one past a single window, at and one
    past two windows, and one of several windows. The checkpoint-sized configurations keep four lengths, at and one
    past one window, one past two and several, so the fixture stays small."""
    stride = budget - min(overlap, budget // 4)
    if budget > 100:
        lengths = [budget, budget + 1, budget + stride + 1, budget + 3 * stride - 7]
        return [words(n, seed + n) for n in lengths]
    lengths = [3, budget, budget + 1, budget + stride, budget + stride + 1, budget + 4 * stride + 3]
    return ["", "   \n\t  "] + [words(n, seed + n) for n in lengths]


def main() -> None:
    preproc, source_sha = reference_preproc()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(FIXTURES / TOKENIZER),
        cls_token="[CLS]",
        sep_token="[SEP]",
        pad_token="[PAD]",
        unk_token="[UNK]",
        model_input_names=["input_ids", "attention_mask"],
    )
    cases = []
    for index, (max_length, query_cap, overlap, query_words) in enumerate(CONFIGS):
        assert max_length >= 2 * query_cap, (max_length, query_cap)
        query = words(query_words, 1000 + index)
        query_ids = tokenizer.encode_plus(query, truncation=True, padding=False, max_length=query_cap)["input_ids"]
        budget = max_length - len(query_ids) - 2
        for document in documents(budget, overlap, 100 * index):
            merged, pids = preproc(
                query, [document], tokenizer=tokenizer, max_length=max_length, max_query_length=query_cap,
                overlap_tokens=overlap,
            )
            assert pids == [0] * len(merged), pids
            for window in merged:
                assert set(window) == {"input_ids", "attention_mask"}, sorted(window)
                assert window["attention_mask"] == [1] * len(window["input_ids"])
                assert window["input_ids"][: len(query_ids)] == query_ids
            cases.append(
                {
                    "max_length": max_length,
                    "query_cap": query_cap,
                    "overlap": overlap,
                    "query": query,
                    "document": document,
                    "query_ids": query_ids,
                    "windows": [window["input_ids"] for window in merged],
                }
            )
    header = {
        "generated_by": "scripts/window_fixture.py",
        "reference": f"{MODEL}@{COMMIT} modeling_xlm_roberta.reranker_tokenize_preproc",
        "reference_source_sha256": source_sha,
        "tokenizer": TOKENIZER,
        "transformers": metadata.version("transformers"),
        "tokenizers": metadata.version("tokenizers"),
    }
    lines = ",\n".join(json.dumps(case) for case in cases)
    OUT.write_text(json.dumps(header)[:-1] + ', "cases": [\n' + lines + "\n]}\n")
    windows = [len(case["windows"]) for case in cases]
    print(f"wrote {OUT} with {len(cases)} cases, {sum(windows)} windows, at most {max(windows)} per document")


if __name__ == "__main__":
    main()
