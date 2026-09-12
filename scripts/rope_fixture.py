#!/usr/bin/env python3
"""Write the RoPE cos/sin tables the Rust unit test compares against (rotate-half convention, F64 then cast)."""

import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "candding" / "tests" / "fixtures" / "rope.json"
HEAD_DIM = 8
POSITIONS = 6


def tables(theta: float) -> tuple[list, list]:
    inv_freq = 1.0 / theta ** (np.arange(0, HEAD_DIM, 2, dtype=np.float64) / HEAD_DIM)
    freqs = np.outer(np.arange(POSITIONS, dtype=np.float64), inv_freq)
    return np.cos(freqs).astype(np.float32).tolist(), np.sin(freqs).astype(np.float32).tolist()


def main() -> None:
    cases = []
    for theta in (1000.0, 10000.0, 1000000.0):
        cos, sin = tables(theta)
        cases.append({"theta": theta, "cos": cos, "sin": sin})
    OUT.write_text(json.dumps({"head_dim": HEAD_DIM, "positions": POSITIONS, "cases": cases}, indent=1) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
