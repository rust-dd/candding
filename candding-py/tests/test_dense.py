import threading

import numpy as np
import pytest
from support import FIXTURES, INPUTS, SHORT_TEXTS, TEXTS, bits, read_safetensors, rust

from candding import CanddingError, TextEmbedding

MODEL = "BAAI/bge-small-en-v1.5"
METHODS = ["embed", "query_embed", "passage_embed"]


@pytest.fixture(scope="module")
def reference():
    return rust("dense", MODEL, TEXTS)


@pytest.fixture(scope="module")
def model(reference):
    # The reference process loads the same weights, so it exits before these load.
    return TextEmbedding(MODEL, device="cpu")


@pytest.mark.parametrize("method", METHODS)
def test_vectors_equal_the_rust_vectors(model, reference, method):
    assert bits(getattr(model, method)(TEXTS)) == [b for row in reference[method] for b in row]


@pytest.mark.parametrize(
    ("method", "golden"), [("embed", "raw"), ("query_embed", "query"), ("passage_embed", "passage")]
)
def test_vectors_match_the_golden_reference_within_the_f32_tolerance(model, method, golden):
    want = read_safetensors(FIXTURES / "BAAI__bge-small-en-v1.5" / "reference.safetensors")[golden]
    got = getattr(model, method)(TEXTS)
    cosine = (got * want).sum(axis=1) / (np.linalg.norm(got, axis=1) * np.linalg.norm(want, axis=1))
    assert cosine.min() >= 0.9999
    assert np.abs(got - want).max() <= 1e-4


def test_token_counts_equal_the_rust_counts(model, reference):
    assert model.token_count(TEXTS) == reference["token_count"]
    assert model.query_token_count(TEXTS) == reference["query_token_count"]
    assert model.passage_token_count(TEXTS) == reference["passage_token_count"]


def test_outputs_have_the_documented_shapes_and_dtypes(model):
    for method in METHODS:
        vectors = getattr(model, method)(SHORT_TEXTS)
        assert vectors.dtype == np.float32
        assert vectors.shape == (len(SHORT_TEXTS), 384)
        assert getattr(model, method)([]).shape == (0, 384)
    for counts in (
        model.token_count(SHORT_TEXTS),
        model.query_token_count(SHORT_TEXTS),
        model.passage_token_count(SHORT_TEXTS),
    ):
        assert isinstance(counts, list)
        assert all(isinstance(count, int) for count in counts)
    assert (model.dim, model.max_length, model.device, model.dtype, model.weights_dtype) == (
        384,
        512,
        "cpu",
        "f32",
        "f32",
    )
    assert model.descriptor["id"] == MODEL


def test_a_call_batch_size_changes_only_the_padding(model):
    assert np.abs(model.embed(TEXTS, batch_size=1) - model.embed(TEXTS)).max() <= 1e-5


def test_a_dim_on_a_model_without_matryoshka_raises(model):
    with pytest.raises(CanddingError) as raised:
        model.embed(TEXTS, dim=128)
    assert raised.value.kind == "MrlUnsupported"


def test_query_embed_takes_an_instruction_or_a_dim_not_both(model):
    with pytest.raises(ValueError):
        model.query_embed(TEXTS, instruction="Represent this sentence", dim=128)


def test_two_threads_embedding_at_once_both_make_progress(model):
    started, finished = threading.Event(), threading.Event()

    def long_call():
        started.set()
        model.embed([INPUTS["long"]] * 16)
        finished.set()

    worker = threading.Thread(target=long_call)
    worker.start()
    started.wait()
    short_calls = 0
    while not finished.is_set():
        model.embed([INPUTS["short"]])
        short_calls += 1
    worker.join()
    # While a call holding the GIL runs, no other thread can start one.
    assert short_calls >= 10, short_calls
