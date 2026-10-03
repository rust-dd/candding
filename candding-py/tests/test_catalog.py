from support import rust

from candding import describe, list_models


def test_list_models_holds_the_rust_catalog_with_each_entry_s_kind():
    reference = rust("catalog")
    models = list_models()
    assert len(models) == sum(len(entries) for entries in reference.values())
    for kind, entries in reference.items():
        assert [{k: v for k, v in model.items() if k != "kind"} for model in models if model["kind"] == kind] == entries
        assert list_models(kind) == [model for model in models if model["kind"] == kind]


def test_describe_keys_each_catalog_that_carries_the_id():
    assert sorted(describe("BAAI/bge-m3")) == ["dense", "multi_vector", "sparse"]
    small = describe("baai/BGE-small-en-v1.5")
    assert list(small) == ["dense"]
    assert small["dense"]["id"] == "BAAI/bge-small-en-v1.5"
    assert small["dense"]["dtype_backends"]["bf16"]["cpu"] == "unsupported"
