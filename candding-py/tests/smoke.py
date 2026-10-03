"""Checks an installed wheel with no network: it imports, converts to NumPy, and has Metal on macOS only."""

import sys
import tempfile

import numpy as np

import candding

row = candding.Bm25TextEmbedding().embed(["The quick brown fox jumps over the lazy dog."])[0]
assert row.indices.dtype == np.uint32 and row.values.dtype == np.float32 and len(row) == 6, row
assert any(model["id"] == "BAAI/bge-small-en-v1.5" for model in candding.list_models("dense"))
kind = None
with tempfile.TemporaryDirectory() as empty:
    try:
        candding.TextEmbedding(empty, device="metal")
    except candding.CanddingError as error:
        kind = error.kind
assert (kind != "BackendNotCompiled") == (sys.platform == "darwin"), kind
print(f"candding {candding.__version__} on Python {sys.version.split()[0]}: ok, metal check {kind}")
