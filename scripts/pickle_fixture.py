#!/usr/bin/env python3
"""Write the torch pickles the weights backend tests load.

The fixtures exist so `candding::weights` can be tested against candle's pickle reader without a 2 GB checkpoint. They
are stored uncompressed, which is what `candle_core::pickle::PthTensors` expects of a torch archive.

`two_tensors.bin` holds C-contiguous tensors, which is what every published checkpoint carries. `transposed.bin` holds
a view whose storage is fortran-contiguous: `PthTensors::get` reads that one back permuted rather than copied, and a
cast to the dtype it already carries would pass the stride through, so the backend makes it contiguous itself. Nothing
in the C-contiguous fixture can tell whether it did."""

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
    save("transposed.bin", {"t": torch.arange(6, dtype=torch.float32).reshape(2, 3).t()})


if __name__ == "__main__":
    main()
