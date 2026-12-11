# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "einops==0.8.1",
#   "huggingface-hub==0.27.1",
#   "numpy==1.25.2",
#   "pillow==10.4.0",
#   "safetensors==0.5.2",
#   "timm==1.0.15",
#   "tokenizers==0.21.0",
#   "torch==2.5.1",
#   "torchvision==0.20.1",
#   "transformers==4.48.0",
# ]
# ///
"""Generate Jina CLIP goldens with `uv run --script scripts/jina_clip_reference.py`.

The Apache-2.0 checkpoint uses the authors' external Jina CLIP reference
implementation, published at the pinned revision under CC BY-NC 4.0.
"""

import argparse
import hashlib
import json
import shutil
import tempfile
from importlib.metadata import version
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from PIL import Image
from safetensors.torch import save_file
from tokenizers import Tokenizer
from transformers import AutoConfig, AutoImageProcessor, AutoModel, AutoTokenizer

MODEL_ID = "jinaai/jina-clip-v1"
REVISION = "ceb3e44ca4d6eceaa4f3fb58b1c1a5748b3f29b6"
CODE_REPO = "jinaai/jina-clip-implementation"
CODE_REVISION = "39e6a55ae971b59bea6e44675d237c99762e7ee2"
BERT_REPO = "jinaai/jina-bert-flash-implementation"
BERT_REVISION = "b78d1595de294f13ffe7b19d6cd63892a6e4e7a4"
WEIGHT_SHA256 = "5140d6df851d217296a10b3961ece2850d22b35bff37af948f2d9db33ae4aec2"
FIXTURES = Path(__file__).resolve().parents[1] / "candding/tests/fixtures"
IMAGES = ["red-apple.png", "blue-sailboat.png"]
TEXTS = [
    "a red apple",
    "a blue sailboat sailing across the ocean",
    "a red [PAD] apple",
    "",
]


def load_model(directory: Path, bert: Path, temporary: Path, offline: bool):
    # Jina's nested text-tower loader omits code_revision. Point its AutoClass
    # mappings at the downloaded Python files so it always uses the pinned commit.
    local_bert = temporary / f"jina_bert_{BERT_REVISION}"
    local_bert.mkdir()
    for source in bert.glob("*.py"):
        shutil.copyfile(source, local_bert / source.name)
    text_config = json.loads((bert / "config.json").read_text())
    text_config["auto_map"] = {
        key: target.removeprefix(BERT_REPO + "--")
        for key, target in text_config["auto_map"].items()
    }
    (local_bert / "config.json").write_text(json.dumps(text_config))
    remote = dict(
        trust_remote_code=True,
        code_revision=CODE_REVISION,
        token=False,
        local_files_only=offline,
    )
    config = AutoConfig.from_pretrained(directory, **remote)
    config.text_config.hf_model_name_or_path = str(local_bert)
    model, loading = AutoModel.from_pretrained(
        directory,
        config=config,
        torch_dtype=torch.float32,
        output_loading_info=True,
        **remote,
    )
    assert not any(loading.values()), loading
    assert (
        CODE_REVISION in type(model).__module__
        and type(model).__name__ == "JinaCLIPModel"
    )
    assert BERT_REVISION in type(model.text_model.transformer).__module__
    model.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    model.preprocess = AutoImageProcessor.from_pretrained(
        directory, use_fast=False, **remote
    )
    assert CODE_REVISION in type(model.preprocess).__module__
    return model.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline", action="store_true", help="use the pinned Hub cache"
    )
    parser.add_argument(
        "--output", type=Path, default=FIXTURES / MODEL_ID.replace("/", "__")
    )
    args = parser.parse_args()
    hub = dict(token=False, local_files_only=args.offline)
    directory = Path(
        snapshot_download(
            MODEL_ID,
            revision=REVISION,
            allow_patterns=[
                "model.safetensors",
                "config.json",
                "preprocessor_config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "vocab.txt",
            ],
            **hub,
        )
    )
    with (directory / "model.safetensors").open("rb") as weights:
        assert hashlib.file_digest(weights, "sha256").hexdigest() == WEIGHT_SHA256
    snapshot_download(CODE_REPO, revision=CODE_REVISION, allow_patterns=["*.py"], **hub)
    bert = Path(
        snapshot_download(
            BERT_REPO,
            revision=BERT_REVISION,
            allow_patterns=["config.json", "*.py"],
            **hub,
        )
    )
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as temporary:
        model = load_model(directory, bert, Path(temporary), args.offline)
    assert all(p.dtype == torch.float32 for p in model.parameters())
    image_directory = FIXTURES / "openai__clip-vit-base-patch32"
    images = []
    for name in IMAGES:
        with Image.open(image_directory / name) as image:
            images.append(image.convert("RGB"))
    options = dict(convert_to_tensor=True, show_progress_bar=False)
    with torch.inference_mode():
        enc = model.tokenizer(
            TEXTS, padding=True, truncation=True, max_length=512, return_tensors="pt"
        )
        text_raw = model.get_text_features(enc)
        image_raw = model.get_image_features(model.preprocess(images)).contiguous()
        text = model.encode_text(TEXTS, **options)
        image = model.encode_image(images, **options)
        torch.testing.assert_close(
            text, torch.nn.functional.normalize(text_raw), atol=1e-6, rtol=0
        )
        torch.testing.assert_close(
            image, torch.nn.functional.normalize(image_raw), atol=1e-6, rtol=0
        )
        text_drift = (
            (model.encode_text(TEXTS, batch_size=1, **options) - text)
            .abs()
            .max()
            .item()
        )
        image_drift = (
            (model.encode_image(images, batch_size=1, **options) - image)
            .abs()
            .max()
            .item()
        )
        scores = text[: len(images)] @ image.T
    assert max(text_drift, image_drift) <= 1e-5, (text_drift, image_drift)
    assert scores.argmax(dim=1).tolist() == scores.argmax(dim=0).tolist() == [0, 1], (
        scores
    )

    ids = [
        row[active.bool()].tolist()
        for row, active in zip(enc.input_ids, enc.attention_mask)
    ]
    published = Tokenizer.from_file(str(directory / "tokenizer.json"))
    published.no_padding()
    published.enable_truncation(max_length=512)
    assert ids == [published.encode(text).ids for text in TEXTS]
    args.output.mkdir(parents=True, exist_ok=True)
    save_file(
        {
            "text": text,
            "image": image,
            "text_raw": text_raw,
            "image_raw": image_raw,
            "similarity": scores,
        },
        str(args.output / "clip.safetensors"),
    )
    meta = {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "weights_sha256": WEIGHT_SHA256,
        "code_repo": CODE_REPO,
        "code_revision": CODE_REVISION,
        "text_code_repo": BERT_REPO,
        "text_code_revision": BERT_REVISION,
        "architecture": type(model).__name__,
        "image_processor": type(model.preprocess).__name__,
        "dtype": "float32",
        "device": "cpu",
        "dim": model.config.projection_dim,
        "max_length": 512,
        "texts": TEXTS,
        "images": IMAGES,
        "image_directory": image_directory.name,
        "token_ids": ids,
        "token_lengths": [len(row) for row in ids],
        "text_to_image_top1": scores.argmax(dim=1).tolist(),
        "image_to_text_top1": scores.argmax(dim=0).tolist(),
        "single_vs_batch_max_abs": {"text": text_drift, "image": image_drift},
        "versions": {
            pkg: version(pkg)
            for pkg in (
                "torch",
                "torchvision",
                "transformers",
                "tokenizers",
                "timm",
                "einops",
                "pillow",
                "numpy",
                "safetensors",
            )
        },
    }
    (args.output / "clip_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"{MODEL_ID}@{REVISION}\ntext/image cosine similarities\n{scores}\n{args.output}"
    )


if __name__ == "__main__":
    main()
