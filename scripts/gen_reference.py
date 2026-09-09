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
from huggingface_hub import hf_hub_download
from safetensors.numpy import save_file
from scipy.stats import spearmanr
from sentence_transformers import SentenceTransformer
from tokenizers import Tokenizer as HfTokenizer

FIXTURES = Path(__file__).resolve().parent.parent / "candding" / "tests" / "fixtures"


def apply(template: str | None, instruction: str | None, text: str) -> str:
    if template is None:
        return text
    return template.replace("{instruction}", instruction or "").replace("{text}", text)


def encode(model: SentenceTransformer, texts: list[str], normalize: bool) -> np.ndarray:
    return model.encode(texts, batch_size=8, normalize_embeddings=normalize, convert_to_numpy=True).astype(np.float32)


def assert_fp32(model: SentenceTransformer, model_id: str) -> None:
    """Some phase-0 repos declare `torch_dtype: float16`; sentence-transformers would otherwise
    compute the whole forward pass in fp16. Force and verify true fp32 parameters."""
    dtype = next(model[0].auto_model.parameters()).dtype
    assert dtype == torch.float32, f"{model_id}: expected float32 parameters, got {dtype}"


def pin_tokenizer_normalizer(model: SentenceTransformer, model_id: str, revision: str | None) -> None:
    """transformers >= 5 can prepend a `Lowercase` normalizer to a BERT tokenizer at runtime even
    when `do_lower_case`/`lowercase` is false on disk. The published `tokenizer.json` is the
    authority candding's Rust tokenizer replays, so pin the runtime normalizer to match it."""
    ondisk_path = hf_hub_download(model_id, "tokenizer.json", revision=revision)
    ondisk = HfTokenizer.from_file(ondisk_path)
    tok = model.tokenizer
    backend = tok.backend_tokenizer if hasattr(tok, "backend_tokenizer") else tok._tokenizer
    if ondisk.normalizer is None:
        if backend.normalizer is not None:
            backend.normalizer = None
        print(f"{model_id}: tokenizer.json declares no normalizer, none pinned")
        return
    ondisk_state = ondisk.normalizer.__getstate__()
    runtime_state = backend.normalizer.__getstate__() if backend.normalizer is not None else None
    backend.normalizer = ondisk.normalizer
    assert backend.normalizer.__getstate__() == ondisk_state, "normalizer pin did not take effect"
    print(f"{model_id}: tokenizer normalizer pinned to on-disk tokenizer.json (runtime differed: {runtime_state != ondisk_state})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--descriptor", required=True, help="JSON from `candding describe <id> --json`")
    parser.add_argument("--revision", default=None)
    args = parser.parse_args()
    desc = json.loads(Path(args.descriptor).read_text())
    items = json.loads((FIXTURES / "inputs.json").read_text())["items"]
    sts = json.loads((FIXTURES / "stsb_mini.json").read_text())

    torch.manual_seed(0)
    model = SentenceTransformer(
        desc["id"], device="cpu", revision=args.revision, model_kwargs={"dtype": torch.float32}
    )
    assert_fp32(model, desc["id"])
    pin_tokenizer_normalizer(model, desc["id"], args.revision)
    model.max_seq_length = desc["default_max_length"]

    texts = [item["text"] for item in items]
    raw = encode(model, texts, desc["normalize"])
    query = encode(model, [apply(desc["query_template"], desc["default_instruction"], t) for t in texts], desc["normalize"])
    passage = encode(model, [apply(desc["passage_template"], None, t) for t in texts], desc["normalize"])

    left = encode(model, [p["a"] for p in sts], True)
    right = encode(model, [p["b"] for p in sts], True)
    spearman = float(spearmanr((left * right).sum(axis=1), [p["score"] for p in sts]).statistic)

    out = FIXTURES / desc["id"].replace("/", "__")
    out.mkdir(parents=True, exist_ok=True)
    save_file({"raw": raw, "query": query, "passage": passage}, str(out / "reference.safetensors"))
    meta = {
        "model_id": desc["id"],
        "revision": args.revision or "main",
        "dim": int(raw.shape[1]),
        "pooling": desc["pooling"],
        "normalize": desc["normalize"],
        "max_length": desc["default_max_length"],
        "n_inputs": len(texts),
        "sts_spearman": spearman,
        "dtype": "float32",
        "tokenizer_pinned": True,
        "generated": dt.date.today().isoformat(),
        "versions": {k: md.version(k) for k in ("sentence-transformers", "transformers", "torch", "safetensors")},
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {out} dim={raw.shape[1]} sts_spearman={spearman:.4f}")


if __name__ == "__main__":
    main()
