import json

import numpy as np
import pytest
from support import FIXTURES, read_safetensors

from candding import CanddingError, ImageEmbedding, TextEmbedding


def test_clip_image_paths_share_the_text_embedding_space():
    directory = FIXTURES / "openai__clip-vit-base-patch32"
    meta = json.loads((directory / "clip_meta.json").read_text())
    model = ImageEmbedding(meta["model_id"], device="cpu", revision=meta["revision"])
    paths = [directory / name for name in meta["images"]]
    images = model.embed([paths[0], str(paths[1])], batch_size=1)
    assert images.dtype == np.float32
    assert images.shape == (len(paths), model.dim)
    assert model.embed([]).shape == (0, model.dim)
    assert np.abs(images - read_safetensors(directory / "clip.safetensors")["image"]).max() < 1e-4
    text = TextEmbedding(meta["model_id"], device="cpu", revision=meta["revision"])
    scores = text.embed(meta["texts"][: len(paths)]) @ images.T
    assert scores.argmax(axis=1).tolist() == meta["text_to_image_top1"]
    assert scores.argmax(axis=0).tolist() == meta["image_to_text_top1"]
    with pytest.raises(CanddingError, match="missing.jpg"):
        model.embed([directory / "missing.jpg"])
