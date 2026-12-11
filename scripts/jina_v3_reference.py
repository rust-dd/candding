# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = ["einops==0.8.1", "huggingface-hub==0.27.1", "numpy==1.25.2", "safetensors==0.5.2", "sentencepiece==0.2.0", "torch==2.5.1", "transformers==4.48.0"]
# ///
"""Generate CPU references with Jina's pinned implementation and non-commercial checkpoint."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModel

MODEL = "jinaai/jina-embeddings-v3"
REVISION = "ab036b023d30b4d1138c4c3bfa9f0c445ab455d6"
CODE = "jinaai/xlm-roberta-flash-implementation"
CODE_REVISION = "bd55a5ec8e6c0fb1d6c26efb4b6a4a74ce8a88d3"
WEIGHTS_SHA256 = "17ca06efd886a065d0081912b04c9e27ef5086a9dd09659cce32aa9c84587f23"
FIXTURES = Path(__file__).resolve().parents[1] / "candding/tests/fixtures"
TEXTS = [
    "Where is the library?",
    "A könyvtár a pályaudvar mellett van.",
    "",
    "one <pad> two",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="read both pinned revisions from the Hub cache",
    )
    parser.add_argument(
        "--output", type=Path, default=FIXTURES / MODEL.replace("/", "__")
    )
    args = parser.parse_args()
    hub = dict(token=False, local_files_only=args.offline)
    directory = Path(
        snapshot_download(
            MODEL,
            revision=REVISION,
            allow_patterns=["*.json", "model.safetensors"],
            **hub,
        )
    )
    snapshot_download(CODE, revision=CODE_REVISION, allow_patterns=["*.py"], **hub)
    with (directory / "model.safetensors").open("rb") as weights:
        assert hashlib.file_digest(weights, "sha256").hexdigest() == WEIGHTS_SHA256

    torch.set_num_threads(4)
    remote = dict(trust_remote_code=True, code_revision=CODE_REVISION, **hub)
    config = AutoConfig.from_pretrained(directory, **remote)
    config.use_flash_attn = False
    model, loading = AutoModel.from_pretrained(
        directory,
        config=config,
        torch_dtype=torch.float32,
        output_loading_info=True,
        **remote,
    )
    assert not any(loading.values()), loading
    assert (
        type(model).__name__ == "XLMRobertaLoRA"
        and CODE_REVISION in type(model).__module__
    )
    assert all(p.dtype == torch.float32 for p in model.parameters())
    model = model.cpu().eval()

    options = dict(
        batch_size=len(TEXTS), convert_to_tensor=True, show_progress_bar=False
    )
    tensors = {}
    for task in [None, *config.lora_adaptations]:
        key = task or "base"
        tensors[key] = model.encode(TEXTS, task=task, **options).contiguous()
        print(f"{key}: {tuple(tensors[key].shape)}", flush=True)
    tensors["unnormalized"] = model.encode(
        TEXTS, task="classification", normalize_embeddings=False, **options
    ).contiguous()
    tensors["truncated_32"] = model.encode(
        TEXTS, task="retrieval.query", truncate_dim=32, **options
    ).contiguous()

    args.output.mkdir(parents=True, exist_ok=True)
    save_file(tensors, args.output / "adapters.safetensors")
    meta = {
        "model_id": MODEL,
        "revision": REVISION,
        "weights_sha256": WEIGHTS_SHA256,
        "code_repo": CODE,
        "code_revision": CODE_REVISION,
        "architecture": type(model).__name__,
        "dtype": "float32",
        "device": "cpu",
        "texts": TEXTS,
        "tasks": config.lora_adaptations,
        "versions": {
            name: version(name)
            for name in (
                "torch",
                "transformers",
                "tokenizers",
                "safetensors",
                "huggingface-hub",
                "einops",
            )
        },
    }
    (args.output / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    main()
