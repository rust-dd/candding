"""mGTE reference for gen_reference.py --sparse --head gte_token_classification.

Use the scripts/remote-code environment, NewForTokenClassification, and both revisions below.
"""

import runpy

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from tokenizers import Tokenizer
from transformers import AutoModelForTokenClassification, AutoTokenizer

MODEL_ID = "Alibaba-NLP/gte-multilingual-base"
REVISION = "9bbca17d9273fd0d03d5725c7a4b0f6b45142062"
CODE_REVISION = "40ced75c3017eb27626c9d4ea981bde21a2662f4"


def load_reference(model_id, args, dtype):
    if (model_id, args.revision, args.code_revision) != (
        MODEL_ID,
        REVISION,
        CODE_REVISION,
    ) or not args.trust_remote_code:
        raise ValueError(
            f"mGTE sparse requires --trust-remote-code --revision {REVISION} --code-revision {CODE_REVISION}"
        )
    script = hf_hub_download(model_id, "scripts/gte_embedding.py", revision=REVISION)
    cls = runpy.run_path(script)["GTEEmbeddidng"]
    # The vendor constructor always loads the current modelling code. Supply its objects at both
    # pinned revisions, then run its encode method unchanged.
    reference = cls.__new__(cls)
    torch.nn.Module.__init__(reference)
    reference.normalized = True
    reference.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=REVISION)
    reference.model, loading = AutoModelForTokenClassification.from_pretrained(
        model_id,
        revision=REVISION,
        code_revision=CODE_REVISION,
        trust_remote_code=True,
        dtype=dtype,
        output_loading_info=True,
    )
    assert not any(loading.values()), loading
    reference.model.to(args.device).eval()
    with safe_open(
        hf_hub_download(model_id, "model.safetensors", revision=REVISION), "pt"
    ) as weights:
        for name in ("weight", "bias"):
            assert weights.get_slice(f"classifier.{name}").get_dtype() == "F16"
    return reference


def decoded_keys(tokenizer, texts):
    """Translate the vendor's string keys to the smallest eligible id with that decoded spelling."""
    excluded = {
        tokenizer.cls_token_id,
        tokenizer.eos_token_id,
        tokenizer.pad_token_id,
        tokenizer.unk_token_id,
    }
    published = Tokenizer.from_file(
        hf_hub_download(MODEL_ID, "tokenizer.json", revision=REVISION)
    )
    published.no_padding()
    published.no_truncation()
    for text in texts:
        assert published.encode(text).ids == tokenizer(text)["input_ids"]
    keys = {}
    for token_id in sorted(set(tokenizer.get_vocab().values()) - excluded):
        decoded = tokenizer.decode([token_id])
        assert published.decode([token_id], skip_special_tokens=False) == decoded
        keys.setdefault(decoded, token_id)
    return keys


def encode_rows(reference, keys, texts, max_length):
    results = reference.encode(
        texts,
        max_length=max_length,
        batch_size=1,
        return_dense=True,
        return_sparse=True,
    )
    return [
        {keys[key]: weight for key, weight in row.items()}
        for row in results["token_weights"]
    ]
