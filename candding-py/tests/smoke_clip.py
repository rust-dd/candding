"""Runs the installed wheel's CLIP encoders and checks caption-to-image retrieval."""

import json
import sys

import numpy as np
from support import FIXTURES, read_safetensors

from candding import ImageEmbedding, TextEmbedding

fixture = FIXTURES / "openai__clip-vit-base-patch32"
meta = json.loads((fixture / "clip_meta.json").read_text())
device = "metal" if sys.platform == "darwin" else "cpu"


def embed(encoder, inputs):
    model = encoder(meta["model_id"], device=device, revision=meta["revision"])
    assert model.device == device, model.device
    rows = model.embed(inputs)
    assert rows.dtype == np.float32 and rows.shape == (len(inputs), meta["dim"]), (rows.dtype, rows.shape)
    return rows


paths = [fixture / name for name in meta["images"]]
images = embed(ImageEmbedding, paths)
texts = embed(TextEmbedding, meta["texts"][: len(paths)])
scores = texts @ images.T
expected = read_safetensors(fixture / "clip.safetensors")["similarity"]
np.testing.assert_allclose(scores, expected, rtol=0, atol=1e-2 if device == "metal" else 1e-4)
assert scores.argmax(axis=1).tolist() == meta["text_to_image_top1"], scores
assert scores.argmax(axis=0).tolist() == meta["image_to_text_top1"], scores
print(f"CLIP cosine similarities on {device}:\n{scores}")
