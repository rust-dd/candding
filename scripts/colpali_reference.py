# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "accelerate==1.0.1",
#   "colpali-engine==0.3.5",
#   "huggingface-hub==0.27.1",
#   "numpy==1.25.2",
#   "peft==0.11.1",
#   "pillow==10.4.0",
#   "safetensors==0.5.2",
#   "sentencepiece==0.2.0",
#   "tokenizers==0.20.3",
#   "torch==2.5.1",
#   "torchvision==0.20.1",
#   "transformers==4.46.1",
# ]
# ///
"""Generate ColPali goldens with `uv run --script scripts/colpali_reference.py`.

The authors' merged checkpoint is published under the Gemma license. Engine
0.3.5 preserves the query prefix and trailing newline used during training.
"""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import torch
from colpali_engine.models import ColPali, ColPaliProcessor
from huggingface_hub import snapshot_download
from PIL import Image
from safetensors.torch import save_file

MODEL_ID = "vidore/colpali-v1.3"
ADAPTER_REVISION = "b5c6dd62125326e6f0b540c1f7b36e901cdc0a11"
CHECKPOINT = "vidore/colpali-v1.3-merged"
REVISION = "c24894ff88e82f6e11d92e89a62572d324969bbc"
WEIGHTS = {
    "model-00001-of-00002.safetensors": "ea254a039c48511ab7a7154a2c5567a3cd2acd78296632302a10291c2e3f2e3c",
    "model-00002-of-00002.safetensors": "aa4a0c14309cbd2f1962386b484fd152f0f133210b9c1b4f5f919b18ebaa8111",
}
FIXTURES = Path(__file__).resolve().parents[1] / "candding/tests/fixtures"
IMAGES = ["red-apple.png", "blue-sailboat.png"]
QUERIES = ["a red apple", "a blue sailboat sailing across the ocean"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline", action="store_true", help="use the pinned Hub cache"
    )
    parser.add_argument(
        "--output", type=Path, default=FIXTURES / MODEL_ID.replace("/", "__")
    )
    args = parser.parse_args()
    directory = Path(
        snapshot_download(
            CHECKPOINT,
            revision=REVISION,
            token=False,
            local_files_only=args.offline,
            allow_patterns=[
                *WEIGHTS,
                "model.safetensors.index.json",
                "config.json",
                "preprocessor_config.json",
                "special_tokens_map.json",
                "tokenizer.json",
                "tokenizer_config.json",
            ],
        )
    )
    for filename, expected in WEIGHTS.items():
        with (directory / filename).open("rb") as shard:
            assert hashlib.file_digest(shard, "sha256").hexdigest() == expected

    torch.set_num_threads(2)
    processor = ColPaliProcessor.from_pretrained(directory)
    query_batch = processor.process_queries(QUERIES)
    model, loading = ColPali.from_pretrained(
        directory,
        torch_dtype=torch.float32,
        attn_implementation="eager",
        low_cpu_mem_usage=True,
        output_loading_info=True,
    )
    assert not any(loading.values()), loading
    model.eval()
    assert all(p.dtype == torch.float32 for p in model.parameters())

    # ColPali consumes the last hidden state. One LM logit suffices and avoids
    # allocating [1030, 257216] unused vocabulary scores per page.
    def forward(batch):
        return model(**batch, use_cache=False, num_logits_to_keep=1)

    image_directory = FIXTURES / "openai__clip-vit-base-patch32"
    pages = []
    with torch.inference_mode():
        rows = forward(query_batch)
        mask = query_batch.attention_mask.bool()
        assert not rows[~mask].count_nonzero()
        queries = [row[active].contiguous() for row, active in zip(rows, mask)]
        single_drift = max(
            (forward(processor.process_queries([query]))[0] - reference)
            .abs()
            .max()
            .item()
            for query, reference in zip(QUERIES, queries)
        )
        assert single_drift <= 1e-5, single_drift
        image_token_id = model.config.image_token_index
        for filename in IMAGES:
            with Image.open(image_directory / filename) as image:
                page = processor.process_images([image])
            assert page.attention_mask.all()
            page_ids = page.input_ids[0]
            image_tokens = int((page_ids == image_token_id).sum())
            assert image_tokens == processor.image_processor.image_seq_length
            assert (page_ids[:image_tokens] == image_token_id).all()
            pages.append(forward(page)[0].contiguous())
        scores = processor.score_multi_vector(queries, pages, device="cpu")
    for row in queries + pages:
        torch.testing.assert_close(
            row.norm(dim=-1), torch.ones(len(row)), atol=1e-6, rtol=0
        )
    assert scores.argmax(dim=1).tolist() == [0, 1], scores

    args.output.mkdir(parents=True, exist_ok=True)
    tensors = {f"query_{i}": row for i, row in enumerate(queries)}
    tensors.update({f"page_{i}": row for i, row in enumerate(pages)})
    save_file({**tensors, "scores": scores}, str(args.output / "colpali.safetensors"))
    meta = {
        "model_id": MODEL_ID,
        "adapter_revision": ADAPTER_REVISION,
        "checkpoint": CHECKPOINT,
        "revision": REVISION,
        "weights_sha256": WEIGHTS,
        "architecture": type(model).__name__,
        "processor": type(processor).__name__,
        "attention_implementation": "eager",
        "source_dtype": "bfloat16",
        "dtype": "float32",
        "device": "cpu",
        "dim": model.dim,
        "queries": QUERIES,
        "query_token_ids": [
            ids[active].tolist() for ids, active in zip(query_batch.input_ids, mask)
        ],
        "query_lengths": [len(row) for row in queries],
        "images": IMAGES,
        "image_directory": image_directory.name,
        "page_lengths": [len(row) for row in pages],
        "image_token_id": image_token_id,
        "image_token_count": image_tokens,
        "page_suffix_ids": page_ids[image_tokens:].tolist(),
        "query_to_page_top1": scores.argmax(dim=1).tolist(),
        "single_vs_batch_max_abs": single_drift,
        "versions": {
            pkg: version(pkg)
            for pkg in (
                "colpali-engine",
                "torch",
                "transformers",
                "tokenizers",
                "pillow",
                "numpy",
                "safetensors",
            )
        },
    }
    (args.output / "colpali_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{CHECKPOINT}@{REVISION}\nquery/page MaxSim\n{scores}\n{args.output}")


if __name__ == "__main__":
    main()
