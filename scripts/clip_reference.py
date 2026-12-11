# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "huggingface-hub==0.27.1",
#   "numpy==1.25.2",
#   "pillow==10.4.0",
#   "safetensors==0.5.2",
#   "tokenizers==0.21.0",
#   "torch==2.5.1",
#   "transformers==4.48.0",
# ]
# ///
"""Regenerate the CLIP goldens with `uv run --script scripts/clip_reference.py`."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from PIL import Image, ImageDraw
from safetensors.torch import save_file
from tokenizers import Tokenizer
from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizerFast

MODEL_ID = "openai/clip-vit-base-patch32"
REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
WEIGHT_SHA256 = "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f"
DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "candding/tests/fixtures"
    / MODEL_ID.replace("/", "__")
)


def draw_images() -> dict[str, Image.Image]:
    """Original drawings, distributed under the repository's MIT OR Apache-2.0 license."""
    apple = Image.new("RGB", (255, 343), (250, 239, 213))
    draw = ImageDraw.Draw(apple)
    draw.ellipse((48, 242, 208, 260), fill=(214, 195, 164))
    draw.polygon(
        [(117, 127), (126, 91), (136, 82), (143, 88), (132, 100), (128, 131)],
        fill=(102, 62, 33),
    )
    draw.ellipse((126, 79, 181, 104), fill=(61, 130, 58))
    draw.ellipse((41, 106, 146, 242), fill=(204, 39, 43))
    draw.ellipse((101, 105, 212, 243), fill=(204, 39, 43))
    draw.ellipse((58, 143, 198, 250), fill=(204, 39, 43))
    draw.arc((52, 117, 106, 181), 190, 262, fill=(249, 129, 115), width=7)

    boat = Image.new("RGB", (389, 257), (185, 225, 244))
    draw = ImageDraw.Draw(boat)
    draw.rectangle((0, 156, 388, 256), fill=(55, 139, 179))
    draw.line((201, 34, 201, 181), fill=(88, 63, 48), width=4)
    draw.polygon([(196, 43), (196, 156), (128, 156)], fill=(248, 248, 226))
    draw.polygon([(206, 56), (266, 151), (206, 151)], fill=(41, 95, 169))
    draw.polygon([(121, 165), (278, 165), (249, 188), (147, 188)], fill=(21, 64, 101))
    for x, y, length in [(34, 186, 36), (261, 202, 44), (104, 221, 80), (187, 241, 53)]:
        draw.line((x, y, x + length, y), fill=(137, 201, 215), width=3)
    return {"red-apple.png": apple, "blue-sailboat.png": boat}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline", action="store_true", help="use an existing pinned Hub snapshot"
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    directory = Path(
        snapshot_download(
            MODEL_ID,
            revision=REVISION,
            token=False,
            local_files_only=args.offline,
            allow_patterns=[
                "pytorch_model.bin",
                "config.json",
                "preprocessor_config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "merges.txt",
                "vocab.json",
            ],
        )
    )
    with (directory / "pytorch_model.bin").open("rb") as weights:
        assert hashlib.file_digest(weights, "sha256").hexdigest() == WEIGHT_SHA256

    torch.set_num_threads(1)
    model, loading = CLIPModel.from_pretrained(
        directory,
        torch_dtype=torch.float32,
        attn_implementation="eager",
        output_loading_info=True,
    )
    assert not loading["missing_keys"] and not loading["mismatched_keys"], loading
    model.eval()
    tokenizer = CLIPTokenizerFast.from_pretrained(directory)
    processor = CLIPImageProcessor.from_pretrained(directory)
    max_length = model.config.text_config.max_position_embeddings
    texts = [
        "a red apple",
        "a blue sailboat sailing across the ocean",
        "a red apple <|endoftext|> and a blue sailboat",
        "",
        "a sailboat " * 85 + "on the ocean",
    ]
    drawings = draw_images()
    images = list(drawings.values())

    def tokenize(batch):
        return tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )

    published = Tokenizer.from_file(str(directory / "tokenizer.json"))
    published.no_padding()
    published.enable_truncation(max_length=max_length)
    for text in texts:
        assert tokenize([text]).input_ids[0].tolist() == published.encode(text).ids

    with torch.inference_mode():
        enc = tokenize(texts)
        pixels = processor(images=images, return_tensors="pt").pixel_values
        out = model(**enc, pixel_values=pixels)
        text_rows, image_rows = (
            out.text_embeds.contiguous(),
            out.image_embeds.contiguous(),
        )
        scores = text_rows[: len(images)] @ image_rows.T
        single_text = torch.cat(
            [model.get_text_features(**tokenize([text])) for text in texts]
        )
        single_image = torch.cat(
            [
                model.get_image_features(
                    pixel_values=processor(image, return_tensors="pt").pixel_values
                )
                for image in images
            ]
        )
        text_drift = (
            (torch.nn.functional.normalize(single_text) - text_rows).abs().max().item()
        )
        image_drift = (
            (torch.nn.functional.normalize(single_image) - image_rows)
            .abs()
            .max()
            .item()
        )

    text_to_image = scores.argmax(dim=1).tolist()
    image_to_text = scores.argmax(dim=0).tolist()
    assert text_to_image == image_to_text == list(range(len(images))), scores
    for rows in [text_rows, image_rows]:
        torch.testing.assert_close(
            rows.norm(dim=1), torch.ones(len(rows)), atol=1e-6, rtol=0
        )
    assert max(text_drift, image_drift) <= 1e-5, (text_drift, image_drift)

    args.output.mkdir(parents=True, exist_ok=True)
    for name, image in drawings.items():
        image.save(args.output / name)
    save_file(
        {"text": text_rows, "image": image_rows, "similarity": scores},
        str(args.output / "clip.safetensors"),
    )
    meta = {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "weights_sha256": WEIGHT_SHA256,
        "dtype": "float32",
        "device": "cpu",
        "architecture": type(model).__name__,
        "attention_implementation": "eager",
        "image_processor": f"{type(processor).__name__} (PIL)",
        "versions": {
            pkg: version(pkg)
            for pkg in (
                "torch",
                "transformers",
                "numpy",
                "pillow",
                "tokenizers",
                "safetensors",
                "huggingface-hub",
            )
        },
        "dim": model.config.projection_dim,
        "max_length": max_length,
        "texts": texts,
        "images": list(drawings),
        "token_lengths": enc.attention_mask.sum(dim=1).tolist(),
        "text_to_image_top1": text_to_image,
        "image_to_text_top1": image_to_text,
        "single_vs_batch_max_abs": {"text": text_drift, "image": image_drift},
    }
    (args.output / "clip_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"{MODEL_ID}@{REVISION}\ntext/image cosine similarities\n{scores}\n{args.output}"
    )


if __name__ == "__main__":
    main()
