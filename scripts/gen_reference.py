#!/usr/bin/env python3
"""Generate golden reference embeddings for one candding model descriptor."""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata as md
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import HfApi, hf_hub_download
from safetensors.numpy import save_file
from scipy.stats import spearmanr
from sentence_transformers import SentenceTransformer
from tokenizers import Tokenizer as HfTokenizer

FIXTURES = Path(__file__).resolve().parent.parent / "candding" / "tests" / "fixtures"
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}


def apply(template: str | None, instruction: str | None, text: str) -> str:
    if template is None:
        return text
    return template.replace("{instruction}", instruction or "").replace("{text}", text)


def encode(model: SentenceTransformer, texts: list[str], normalize: bool) -> np.ndarray:
    return model.encode(texts, batch_size=8, normalize_embeddings=normalize, convert_to_numpy=True).astype(np.float32)


def assert_dtype(model: SentenceTransformer, model_id: str, expected: torch.dtype) -> None:
    """Several repos declare their own `torch_dtype` (fp16 for gte and mxbai, bf16 for Qwen3), and sentence-transformers
    would run the forward pass in it. Force the requested dtype and verify the parameters carry it."""
    dtype = next(model[0].auto_model.parameters()).dtype
    assert dtype == expected, f"{model_id}: expected {expected} parameters, got {dtype}"


def pin_tokenizer(model: SentenceTransformer, model_id: str, revision: str | None) -> None:
    """sentence-transformers rebuilds the tokenizer from the repository's other files, and the result can differ from
    the published `tokenizer.json` in two places. The normalizer gains `Lowercase` when `sentence_bert_config.json`
    says `do_lower_case: true` (all four bge repositories do). The pre-tokenizer gains a `WhitespaceSplit` in front of
    `Metaspace` for some SentencePiece repositories (multilingual-e5-small), which changes any input whose normalized
    form ends in whitespace: the published tokenizer keeps a trailing `_` token that the runtime form drops, so
    `" x "` keeps a trailing token the runtime form drops, and a whitespace-only input becomes one token rather than
    none. candding replays `tokenizer.json`, so both are pinned to it. Both
    `intfloat/multilingual-e5-small` and `BAAI/bge-m3` publish a bare `Metaspace` and are rebuilt this way. A sweep of
    all 21 catalog ids found no other difference in token ids: the three Qwen3-Embedding repositories differ in
    `ByteLevel(trim_offsets)`, which moves offsets rather than tokens and leaves their references untouched."""
    ondisk_path = hf_hub_download(model_id, "tokenizer.json", revision=revision)
    ondisk = HfTokenizer.from_file(ondisk_path)
    tok = model.tokenizer
    backend = tok.backend_tokenizer if hasattr(tok, "backend_tokenizer") else tok._tokenizer
    if ondisk.normalizer is None:
        if backend.normalizer is not None:
            backend.normalizer = None
            print(f"{model_id}: runtime normalizer removed, tokenizer.json declares none")
        else:
            print(f"{model_id}: no normalizer on disk or at runtime")
        pin_pre_tokenizer(backend, ondisk, model_id)
        return
    ondisk_state = ondisk.normalizer.__getstate__()
    runtime_state = backend.normalizer.__getstate__() if backend.normalizer is not None else None
    backend.normalizer = ondisk.normalizer
    assert backend.normalizer.__getstate__() == ondisk_state, "normalizer pin did not take effect"
    print(f"{model_id}: tokenizer normalizer pinned to on-disk tokenizer.json (runtime differed: {runtime_state != ondisk_state})")
    pin_pre_tokenizer(backend, ondisk, model_id)


def pin_pre_tokenizer(backend: HfTokenizer, ondisk: HfTokenizer, model_id: str) -> None:
    """The pre-tokenizer half of the pin; see `pin_tokenizer`."""
    if ondisk.pre_tokenizer is None:
        if backend.pre_tokenizer is not None:
            backend.pre_tokenizer = None
            print(f"{model_id}: runtime pre-tokenizer removed, tokenizer.json declares none")
        return
    ondisk_state = ondisk.pre_tokenizer.__getstate__()
    runtime_state = backend.pre_tokenizer.__getstate__() if backend.pre_tokenizer is not None else None
    backend.pre_tokenizer = ondisk.pre_tokenizer
    assert backend.pre_tokenizer.__getstate__() == ondisk_state, "pre-tokenizer pin did not take effect"
    print(f"{model_id}: tokenizer pre-tokenizer pinned to on-disk tokenizer.json (runtime differed: {runtime_state != ondisk_state})")


def token_count(model: SentenceTransformer, text: str) -> int:
    """Tokens the reference model sees, special tokens included, truncated like candding truncates."""
    return len(model.tokenizer(text, truncation=True, max_length=model.max_seq_length)["input_ids"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--descriptor", required=True, help="JSON from `candding describe <id> --json`")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="float32", help="bfloat16 only for models whose fp32 weights do not fit")
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    args = parser.parse_args()
    desc = json.loads(Path(args.descriptor).read_text())
    items = json.loads((FIXTURES / "inputs.json").read_text())["items"]
    sts = json.loads((FIXTURES / "stsb_mini.json").read_text())

    torch.manual_seed(0)
    model = SentenceTransformer(
        desc["id"], device=args.device, revision=args.revision, model_kwargs={"dtype": DTYPES[args.dtype]}
    )
    assert_dtype(model, desc["id"], DTYPES[args.dtype])
    pin_tokenizer(model, desc["id"], args.revision)
    model.max_seq_length = desc["default_max_length"]

    texts = [item["text"] for item in items]
    raw = encode(model, texts, desc["normalize"])
    query = encode(model, [apply(desc["query_template"], desc["default_instruction"], t) for t in texts], desc["normalize"])
    passage = encode(model, [apply(desc["passage_template"], None, t) for t in texts], desc["normalize"])

    left = encode(model, [p["a"] for p in sts], True)
    right = encode(model, [p["b"] for p in sts], True)
    spearman = float(spearmanr((left * right).sum(axis=1), [p["score"] for p in sts]).statistic)

    long_text = next(item["text"] for item in items if item["name"] == "long")
    commit = HfApi().model_info(desc["id"], revision=args.revision).sha

    out = FIXTURES / desc["id"].replace("/", "__")
    out.mkdir(parents=True, exist_ok=True)
    save_file({"raw": raw, "query": query, "passage": passage}, str(out / "reference.safetensors"))
    meta = {
        "model_id": desc["id"],
        "revision": args.revision or "main",
        "commit": commit,
        "dim": int(raw.shape[1]),
        "pooling": desc["pooling"],
        "normalize": desc["normalize"],
        "max_length": desc["default_max_length"],
        "n_inputs": len(texts),
        "sts_spearman": spearman,
        "dtype": args.dtype,
        "device": args.device,
        "empty_tokens": token_count(model, ""),
        "long_tokens": token_count(model, long_text),
        "tokenizer_pinned": True,
        "generated": dt.date.today().isoformat(),
        "versions": {k: md.version(k) for k in ("sentence-transformers", "transformers", "torch", "safetensors")},
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {out} dim={raw.shape[1]} dtype={args.dtype} device={args.device} sts_spearman={spearman:.4f}")


if __name__ == "__main__":
    main()
