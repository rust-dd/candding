import numpy as np
from support import INPUTS

from candding import TextEmbedding

MODEL = "BAAI/bge-small-en-v1.5"


def test_the_keywords_reach_the_builder():
    model = TextEmbedding(MODEL, device="cpu", normalize=False, max_length=16, batch_size=2, revision="main")
    assert model.max_length == 16
    assert model.token_count([INPUTS["long"]]) == [16]
    norms = np.linalg.norm(model.embed([INPUTS["short"], INPUTS["batch_a"]]), axis=1)
    assert np.abs(norms - 1.0).min() > 1e-3


def test_a_dtype_loads_the_weights_in_it():
    model = TextEmbedding(MODEL, device="cpu", dtype="f16")
    assert (model.dtype, model.weights_dtype) == ("f16", "f16")
