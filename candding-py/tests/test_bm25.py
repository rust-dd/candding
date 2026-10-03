import numpy as np
import pytest
from support import TEXTS, bits, rust

from candding import Bm25TextEmbedding, SparseEmbedding

METHODS = ["embed", "query_embed", "passage_embed"]


@pytest.fixture(scope="module")
def reference():
    return rust("bm25", texts=TEXTS)


@pytest.fixture(scope="module")
def model():
    return Bm25TextEmbedding()


@pytest.mark.parametrize("method", METHODS)
def test_rows_equal_the_rust_rows(model, reference, method):
    rows = getattr(model, method)(TEXTS)
    assert [row.indices.tolist() for row in rows] == [want["indices"] for want in reference[method]]
    assert [bits(row.values) for row in rows] == [want["values"] for want in reference[method]]


def test_rows_have_the_documented_types(model):
    for method in METHODS:
        rows = getattr(model, method)(TEXTS)
        assert len(rows) == len(TEXTS)
        for row in rows:
            assert isinstance(row, SparseEmbedding)
            assert row.indices.dtype == np.uint32
            assert row.values.dtype == np.float32
            assert row.indices.shape == row.values.shape == (len(row),)
        assert getattr(model, method)([]) == []
    assert model.descriptor["id"] == "Qdrant/bm25"


def test_the_query_side_weighs_every_term_once(model):
    query, passage = model.query_embed(["dog dog dog cat"])[0], model.passage_embed(["dog dog dog cat"])[0]
    assert query.values.tolist() == [1.0, 1.0]
    assert query.indices.tolist() == passage.indices.tolist()
    assert passage.values.tolist() != query.values.tolist()
