import numpy as np
import pytest
from support import SHORT_TEXTS, TEXTS, bits, rust

from candding import MultiVectorTextEmbedding

MODEL = "answerdotai/answerai-colbert-small-v1"
METHODS = ["embed", "query_embed", "passage_embed"]


@pytest.fixture(scope="module")
def reference():
    return rust("multi_vector", MODEL, TEXTS)


@pytest.fixture(scope="module")
def model(reference):
    # The reference process loads the same weights, so it exits before these load.
    return MultiVectorTextEmbedding(MODEL, device="cpu")


@pytest.mark.parametrize("method", METHODS)
def test_matrices_equal_the_rust_matrices(model, reference, method):
    matrices = getattr(model, method)(TEXTS)
    assert [matrix.shape for matrix in matrices] == [(want["rows"], want["dim"]) for want in reference[method]]
    assert [bits(matrix) for matrix in matrices] == [want["values"] for want in reference[method]]


def test_scores_equal_the_rust_scores(model, reference):
    queries, passages = model.query_embed(TEXTS), model.passage_embed(TEXTS)
    scores = [[bits(model.score(query, passage))[0] for passage in passages] for query in queries]
    assert scores == reference["score"]


def test_token_counts_equal_the_rust_counts(model, reference):
    assert model.token_count(TEXTS) == reference["token_count"]


def test_matrices_have_the_documented_shapes_and_dtypes(model):
    for method in METHODS:
        matrices = getattr(model, method)(SHORT_TEXTS)
        assert len(matrices) == len(SHORT_TEXTS)
        for matrix in matrices:
            assert matrix.dtype == np.float32
            assert matrix.ndim == 2
            assert matrix.shape[1] == 96
        assert getattr(model, method)([]) == []
    assert isinstance(model.score(matrices[0], matrices[1]), float)
    assert (model.max_length, model.device, model.dtype, model.weights_dtype) == (300, "cpu", "f32", "f32")
    assert model.descriptor["id"] == MODEL


def test_score_refuses_rows_of_unequal_width(model):
    with pytest.raises(ValueError):
        model.score(np.zeros((2, 96), np.float32), np.zeros((3, 95), np.float32))
