"""Measure warm, single-input inference using the installed candding package."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import candding
import numpy as np

FIXTURES = Path(__file__).resolve().parents[1] / "candding/tests/fixtures"
METADATA = {
    "openai/clip-vit-base-patch32": FIXTURES / "openai__clip-vit-base-patch32/clip_meta.json",
    "jinaai/jina-clip-v1": FIXTURES / "jinaai__jina-clip-v1/clip_meta.json",
    "vidore/colpali-v1.3": FIXTURES / "vidore__colpali-v1.3/colpali_meta.json",
}
IMAGE = FIXTURES / "openai__clip-vit-base-patch32/blue-sailboat.png"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=METADATA)
    parser.add_argument("device", choices=("cpu", "metal"))
    parser.add_argument("input", choices=("image", "text"))
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    revision = json.loads(METADATA[args.model].read_text())["revision"]
    image = args.input == "image"
    if args.model == "vidore/colpali-v1.3":
        model = candding.MultiVectorImageEmbedding(args.model, device=args.device, revision=revision)
        embed = model.embed if image else model.query_embed
    else:
        encoder = candding.ImageEmbedding if image else candding.TextEmbedding
        model = encoder(args.model, device=args.device, revision=revision)
        embed = model.embed
    inputs = [IMAGE] if image else ["a blue sailboat"]
    first = embed(inputs)[0]
    if not first.size or not np.isfinite(first).all():
        raise ValueError("Warm-up returned an empty or non-finite embedding")
    elapsed_ms = []
    for _ in range(args.repeats):
        start = perf_counter_ns()
        embed(inputs)
        elapsed_ms.append((perf_counter_ns() - start) / 1e6)
    print(
        json.dumps(
            {
                "version": candding.__version__,
                "revision": revision,
                "model": args.model,
                "device": model.device,
                "input": args.input,
                "weights_dtype": model.weights_dtype,
                "shape": list(first.shape),
                "median_ms": median(elapsed_ms),
                "samples_ms": elapsed_ms,
            }
        )
    )


if __name__ == "__main__":
    main()
