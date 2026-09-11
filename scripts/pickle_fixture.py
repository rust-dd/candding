#!/usr/bin/env python3
"""Write the two-tensor torch pickle the weights backend test loads.

The fixture exists so `candding::weights` can be tested against candle's pickle reader without a 2 GB checkpoint. It is
stored uncompressed, which is what `candle_core::pickle::PthTensors` expects of a torch archive."""

from pathlib import Path

import torch

OUT = Path(__file__).resolve().parent.parent / "candding" / "tests" / "fixtures" / "pickle" / "two_tensors.bin"


def main() -> None:
    state = {
        "a": torch.tensor([1.5, -2.0], dtype=torch.float32),
        "w": torch.arange(6, dtype=torch.float32).reshape(2, 3),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, OUT, _use_new_zipfile_serialization=True)
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes) with {sorted(state)}")


if __name__ == "__main__":
    main()
