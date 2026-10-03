import numpy as np
import pytest
from support import INPUTS, SHORT_TEXTS, TEXTS, bits, rust

from candding import SparseEmbedding, SparseTextEmbedding

MODEL = "prithivida/Splade_PP_en_v1"
METHODS = ["embed", "query_embed", "passage_embed"]


@pytest.fixture(scope="module")
def reference():
    return rust("sparse", MODEL, TEXTS)


@pytest.fixture(scope="module")
def model(reference):
    # The reference process loads the same weights, so it exits before these load.
    return SparseTextEmbedding(MODEL, device="cpu")


@pytest.mark.parametrize("method", METHODS)
def test_rows_equal_the_rust_rows(model, reference, method):
    rows = getattr(model, method)(TEXTS)
    assert [row.indices.tolist() for row in rows] == [want["indices"] for want in reference[method]]
    assert [bits(row.values) for row in rows] == [want["values"] for want in reference[method]]


def test_token_counts_equal_the_rust_counts(model, reference):
    assert model.token_count(TEXTS) == reference["token_count"]


def test_rows_have_the_documented_types(model):
    for method in METHODS:
        rows = getattr(model, method)(SHORT_TEXTS)
        assert len(rows) == len(SHORT_TEXTS)
        for row in rows:
            assert isinstance(row, SparseEmbedding)
            assert row.indices.dtype == np.uint32
            assert row.values.dtype == np.float32
            assert row.indices.shape == row.values.shape == (len(row),)
        assert getattr(model, method)([]) == []
    assert (model.max_length, model.device, model.dtype, model.weights_dtype) == (512, "cpu", "f32", "f32")
    assert model.descriptor["id"] == MODEL


def test_dot_sums_the_products_of_the_shared_indices(model):
    a, b = model.embed([INPUTS["batch_a"], INPUTS["batch_b"]])
    shared = dict(zip(b.indices.tolist(), b.values.tolist()))
    want = sum(value * shared[index] for index, value in zip(a.indices.tolist(), a.values.tolist()) if index in shared)
    assert isinstance(a.dot(b), float)
    assert a.dot(b) == pytest.approx(want, rel=1e-5)
