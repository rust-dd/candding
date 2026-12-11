import json

import numpy as np
import pytest
from support import FIXTURES, read_safetensors

from candding import CanddingError, MultiVectorImageEmbedding


def test_colpali_refuses_explicit_f32_on_cpu():
    with pytest.raises(CanddingError) as refused:
        MultiVectorImageEmbedding("vidore/colpali-v1.3", device="cpu", dtype="f32")
    assert refused.value.kind == "UnsupportedOnDevice"


def test_colpali_paths_queries_and_maxsim_match_the_training_implementation():
    directory = FIXTURES / "vidore__colpali-v1.3"
    meta = json.loads((directory / "colpali_meta.json").read_text())
    expected = read_safetensors(directory / "colpali.safetensors")
    model = MultiVectorImageEmbedding(meta["model_id"], revision=meta["revision"], device="cpu", batch_size=1)
    assert (model.dim, model.device, model.dtype) == (128, "cpu", "f16")
    assert (model.weights_dtype, model.compute_dtype) == ("f16", "f32")
    assert model.descriptor["id"] == meta["checkpoint"]
    assert model.query_token_count(meta["queries"]) == meta["query_lengths"]
    assert model.embed([]) == model.query_embed([]) == []

    queries = model.query_embed(meta["queries"], batch_size=2)
    paths = [FIXTURES / meta["image_directory"] / name for name in meta["images"]]
    pages = model.embed([paths[0], str(paths[1])])
    for role, matrices, lengths, atol in [
        ("query", queries, meta["query_lengths"], 1e-4),
        ("page", pages, meta["page_lengths"], 1e-3),
    ]:
        assert [matrix.shape for matrix in matrices] == [(count, model.dim) for count in lengths]
        for i, matrix in enumerate(matrices):
            assert matrix.dtype == np.float32
            np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-5, rtol=0)
            ref = expected[f"{role}_{i}"]
            np.testing.assert_allclose(matrix, ref, atol=atol, rtol=0)
            assert (matrix * ref).sum(axis=1).min() >= 0.99999
    scores = np.array([[model.score(query, page) for page in pages] for query in queries])
    np.testing.assert_allclose(scores, expected["scores"], atol=1e-3, rtol=0)
    assert scores.argmax(axis=1).tolist() == meta["query_to_page_top1"]
    with pytest.raises(CanddingError, match="missing.png"):
        model.embed([directory / "missing.png"])
    with pytest.raises(ValueError, match="components"):
        model.score(queries[0], pages[0][:, :-1])
