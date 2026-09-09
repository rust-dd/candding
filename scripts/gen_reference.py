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
from safetensors.numpy import save_file
from scipy.stats import spearmanr
from sentence_transformers import SentenceTransformer

FIXTURES = Path(__file__).resolve().parent.parent / "candding" / "tests" / "fixtures"


def apply(template: str | None, instruction: str | None, text: str) -> str:
    if template is None:
        return text
    return template.replace("{instruction}", instruction or "").replace("{text}", text)


def encode(model: SentenceTransformer, texts: list[str], normalize: bool) -> np.ndarray:
    return model.encode(texts, batch_size=8, normalize_embeddings=normalize, convert_to_numpy=True).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--descriptor", required=True, help="JSON from `candding describe <id> --json`")
    parser.add_argument("--revision", default=None)
    args = parser.parse_args()
    desc = json.loads(Path(args.descriptor).read_text())
    items = json.loads((FIXTURES / "inputs.json").read_text())["items"]
    sts = json.loads((FIXTURES / "stsb_mini.json").read_text())

    torch.manual_seed(0)
    model = SentenceTransformer(desc["id"], device="cpu", revision=args.revision)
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
        "generated": dt.date.today().isoformat(),
        "versions": {k: md.version(k) for k in ("sentence-transformers", "transformers", "torch", "safetensors")},
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {out} dim={raw.shape[1]} sts_spearman={spearman:.4f}")


if __name__ == "__main__":
    main()
