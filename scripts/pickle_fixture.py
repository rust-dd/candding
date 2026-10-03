#!/usr/bin/env python3
"""Write the torch pickles the weights backend and the two `BAAI/bge-m3` head loaders test load."""

from pathlib import Path

import torch

FIXTURES = Path(__file__).resolve().parent.parent / "candding" / "tests" / "fixtures" / "pickle"


def save(name: str, state: dict[str, torch.Tensor]) -> None:
    out = FIXTURES / name
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, out, _use_new_zipfile_serialization=True)
    print(f"wrote {out} ({out.stat().st_size} bytes) with {sorted(state)}")


def main() -> None:
    save(
        "two_tensors.bin",
        {
            "a": torch.tensor([1.5, -2.0], dtype=torch.float32),
            "w": torch.arange(6, dtype=torch.float32).reshape(2, 3),
        },
    )
    # Fortran-contiguous: `PthTensors::get` returns it permuted, so the backend must make it contiguous itself.
    save("transposed.bin", {"t": torch.arange(6, dtype=torch.float32).reshape(2, 3).t()})
    # bge-m3's head layout at a committable size; halves and quarters are exact in float16, so no tolerance.
    save(
        "linear_head.bin",
        {
            "weight": torch.tensor([[1.5, -2.0, 0.5, 0.25]], dtype=torch.float16),
            "bias": torch.tensor([0.75], dtype=torch.float16),
        },
    )


if __name__ == "__main__":
    main()
