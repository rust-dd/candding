#!/usr/bin/env python3
"""Sample 20 STS-B test pairs into candding/tests/fixtures/stsb_mini.json."""

import json
import random
from pathlib import Path

from datasets import load_dataset

OUT = Path(__file__).resolve().parent.parent / "candding" / "tests" / "fixtures" / "stsb_mini.json"


def main() -> None:
    rows = load_dataset("sentence-transformers/stsb", split="test")
    picked = random.Random(42).sample(range(len(rows)), 20)
    pairs = [
        {"a": rows[i]["sentence1"], "b": rows[i]["sentence2"], "score": float(rows[i]["score"])}
        for i in picked
    ]
    OUT.write_text(json.dumps(pairs, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
