import pytest

from candding import (
    Bm25TextEmbedding,
    CanddingError,
    MultiVectorImageEmbedding,
    MultiVectorTextEmbedding,
    SparseTextEmbedding,
    TextCrossEncoder,
    TextEmbedding,
    describe,
    list_models,
)

ENCODERS = [
    (TextEmbedding, "BAAI/bge-small-en-v1.5"),
    (SparseTextEmbedding, "prithivida/Splade_PP_en_v1"),
    (MultiVectorImageEmbedding, "vidore/colpali-v1.3"),
    (MultiVectorTextEmbedding, "answerdotai/answerai-colbert-small-v1"),
    (TextCrossEncoder, "cross-encoder/ms-marco-MiniLM-L6-v2"),
]


def test_candding_error_is_an_exception_with_the_rust_message():
    assert issubclass(CanddingError, Exception)
    with pytest.raises(CanddingError) as raised:
        TextEmbedding("BAAI/bge-small-en-v1.5", device="cpu", dtype="bf16")
    assert raised.value.kind == "UnsupportedOnDevice"
    assert str(raised.value) == "model `BAAI/bge-small-en-v1.5` cannot run on cpu: bf16 matmul is not supported"


@pytest.mark.parametrize(("cls", "model_id"), ENCODERS)
def test_bf16_on_the_cpu_raises_unsupported_on_device(cls, model_id):
    with pytest.raises(CanddingError) as raised:
        cls(model_id, device="cpu", dtype="bf16")
    assert raised.value.kind == "UnsupportedOnDevice"


@pytest.mark.parametrize(("cls", "model_id"), ENCODERS)
def test_a_bad_device_string_raises_value_error(cls, model_id):
    with pytest.raises(ValueError, match="device"):
        cls(model_id, device="gpu")


@pytest.mark.parametrize(("cls", "model_id"), ENCODERS)
def test_a_bad_dtype_string_raises_value_error(cls, model_id):
    with pytest.raises(ValueError, match="dtype"):
        cls(model_id, device="cpu", dtype="f64")


def test_a_load_that_cannot_fit_names_both_sizes(monkeypatch):
    monkeypatch.setenv("CANDDING_TEST_MEMORY_BUDGET", "1000")
    with pytest.raises(CanddingError) as raised:
        TextEmbedding("BAAI/bge-small-en-v1.5", device="cpu")
    assert raised.value.kind == "InsufficientMemory"
    assert str(raised.value) == (
        "model `BAAI/bge-small-en-v1.5` needs 0.13 GB for its weights, but the cpu device has 0.00 GB available: "
        "load it in a smaller dtype, on another device, or choose a smaller model"
    )


@pytest.mark.parametrize(("cls", "model_id"), ENCODERS)
def test_a_budget_below_the_weights_raises_insufficient_memory(monkeypatch, cls, model_id):
    monkeypatch.setenv("CANDDING_TEST_MEMORY_BUDGET", "1000")
    with pytest.raises(CanddingError) as raised:
        cls(model_id, device="cpu")
    assert raised.value.kind == "InsufficientMemory"


def test_another_catalogs_id_raises_before_anything_loads():
    with pytest.raises(CanddingError) as raised:
        TextEmbedding("prithivida/Splade_PP_en_v1", device="cpu")
    assert raised.value.kind == "NonDenseModel"
    with pytest.raises(CanddingError) as raised:
        SparseTextEmbedding("Qdrant/bm25", device="cpu")
    assert raised.value.kind == "ComputedSparseModel"


def test_bad_arguments_raise_value_error():
    with pytest.raises(ValueError):
        Bm25TextEmbedding("prithivida/Splade_PP_en_v1")
    with pytest.raises(ValueError):
        list_models("image")
    with pytest.raises(ValueError):
        describe("rust-dd/not-a-model")


def test_texts_must_be_a_sequence_of_strings():
    with pytest.raises(TypeError):
        Bm25TextEmbedding().embed("one string, not a list")
