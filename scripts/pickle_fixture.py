#!/usr/bin/env python3
"""Write the torch pickles the weights backend and the two `BAAI/bge-m3` head loaders test load.

The fixtures exist so `candding::weights`, `models::multi_vector::m3_colbert` and `models::sparse::m3` can be tested
against candle's pickle reader without a 2 GB checkpoint. They are stored uncompressed, which is what
`candle_core::pickle::PthTensors` expects of a torch archive.

`two_tensors.bin` holds C-contiguous tensors, which is what every published checkpoint carries. `transposed.bin` holds
a view whose storage is fortran-contiguous: `PthTensors::get` reads that one back permuted rather than copied, and a
cast to the dtype it already carries would pass the stride through, so the backend makes it contiguous itself. Nothing
in the C-contiguous fixture can tell whether it did.

`linear_head.bin` holds a `weight`/`bias` pair shaped like the one small `Linear` layer both `colbert_linear.pt`
(`M3Colbert::load`) and `sparse_linear.pt` (`M3Sparse::load`) publish for `BAAI/bge-m3` — `(1, 4)`/`(1,)` rather than
the real `(1024, 1024)`/`(1024,)` and `(1, 1024)`/`(1,)`, small enough to commit, real enough that both loaders' own
pickle-reading path — opening the archive and finding tensors by name — runs against genuine `torch.save` output
rather than the hand-built tensors `from_raw_head` takes everywhere else in each module's own tests. Values are exact
in float16 (halves and quarters) so a round trip through the reader needs no tolerance to check against."""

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
    save(
        "linear_head.bin",
        {
            "weight": torch.tensor([[1.5, -2.0, 0.5, 0.25]], dtype=torch.float16),
            "bias": torch.tensor([0.75], dtype=torch.float16),
        },
    )


if __name__ == "__main__":
    main()
