import numpy as np
import pytest
from support import TEXTS, bits, rust

from candding import CanddingError, TextCrossEncoder

MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
QUERY = "How do embedding models turn text into vectors?"


@pytest.fixture(scope="module")
def reference():
    return rust("rerank", MODEL, TEXTS, QUERY)


@pytest.fixture(scope="module")
def model(reference):
    # The reference process loads the same weights, so it exits before these load.
    return TextCrossEncoder(MODEL, device="cpu")


def test_scores_are_the_rust_scores_in_input_order(model, reference):
    scores = np.asarray(reference["rerank"], dtype=np.uint32).view(np.float32).tolist()
    got = model.rerank(QUERY, TEXTS)
    assert [index for index, _ in got] == list(range(len(TEXTS)))
    assert bits([score for _, score in got]) == bits(scores)


def test_pair_counts_equal_the_rust_counts(model, reference):
    assert model.pair_token_count(QUERY, TEXTS) == reference["pair_token_count"]
    assert model.pair_window_count(QUERY, TEXTS) == reference["pair_window_count"]


def test_the_ranking_has_the_documented_types(model):
    ranked = model.rerank(QUERY, TEXTS, batch_size=2)
    assert all(isinstance(index, int) and isinstance(score, float) for index, score in ranked)
    assert [index for index, _ in ranked] == list(range(len(TEXTS)))
    assert model.rerank(QUERY, []) == []
    assert (model.max_length, model.device, model.dtype, model.weights_dtype) == (512, "cpu", "f32", "f32")
    assert model.descriptor["id"] == MODEL


@pytest.mark.parametrize("method", ["rerank", "pair_token_count"])
def test_an_instruction_on_a_pair_reranker_raises(model, method):
    with pytest.raises(CanddingError) as raised:
        getattr(model, method)(QUERY, TEXTS, instruction="Judge relevance")
    assert raised.value.kind == "InstructionOnPairInput"
