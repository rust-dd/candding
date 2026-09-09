#!/usr/bin/env python3
"""Write the shared golden inputs to candding/tests/fixtures/inputs.json."""

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "candding" / "tests" / "fixtures" / "inputs.json"

PARAGRAPH = (
    "Dense retrieval systems encode documents and queries into a shared vector space so that "
    "semantic similarity becomes a simple dot product. Modern embedding models are trained with "
    "contrastive objectives on billions of pairs, which teaches them to place paraphrases close "
    "together and unrelated passages far apart. Long inputs are truncated to the model's maximum "
    "sequence length, so anything beyond that limit never influences the final vector."
)

ITEMS = [
    ("short", "The quick brown fox jumps over the lazy dog."),
    ("long", " ".join(f"Part {i}: {PARAGRAPH}" for i in range(1, 13))),
    ("multilingual", "Árvíztűrő tükörfúrógép — 東京タワーは高いです。Ça va très bien, merci!"),
    ("empty", ""),
    ("whitespace", "   \n\t  "),
    (
        "code",
        'fn main() { let xs: Vec<f32> = (0..10).map(|i| i as f32 * 0.5).collect(); println!("{:?}", xs); }',
    ),
    ("batch_a", "Embeddings map text to vectors."),
    (
        "batch_b",
        "A much longer sentence that talks about how vector databases such as Qdrant store dense and "
        "sparse representations for retrieval, filtering and hybrid search over millions of points.",
    ),
    ("batch_c", "Short."),
]


def main() -> None:
    items = [{"name": name, "text": text} for name, text in ITEMS]
    OUT.write_text(json.dumps({"items": items}, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {OUT} with {len(items)} items; long item has {len(items[1]['text'].split())} words")


if __name__ == "__main__":
    main()
