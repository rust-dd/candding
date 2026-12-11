# candding

Candding generates embeddings locally with Rust's Candle. CLIP maps images and captions into a shared vector space. ColPali returns token vectors for document pages and text queries. Text models also support dense, sparse and multi-vector embeddings and reranking.

```bash
pip install candding
```

## Rank images by caption

This example downloads two sample PNGs and compares them with one caption. CLIP returns unit-length vectors, so their dot product gives the cosine similarity. Higher scores indicate a closer match.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

from candding import ImageEmbedding, TextEmbedding

samples = (
    "https://raw.githubusercontent.com/rust-dd/candding/"
    "ab7a20b044735a30b524adc42806aed056243672/candding/tests/fixtures/openai__clip-vit-base-patch32"
)
model = "openai/clip-vit-base-patch32"
revision = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
names = ["red-apple.png", "blue-sailboat.png"]
caption = "a blue sailboat sailing across the ocean"

with TemporaryDirectory() as directory:
    paths = [Path(directory) / name for name in names]
    for path in paths:
        urlretrieve(f"{samples}/{path.name}", path)
    images = ImageEmbedding(model, revision=revision).embed(paths)

text = TextEmbedding(model, revision=revision).embed([caption])[0]
scores = images @ text
for index in scores.argsort()[::-1]:
    print(f"{scores[index]:.3f}  {names[index]}")
```

```text
0.349  blue-sailboat.png
0.132  red-apple.png
```

## Embed and rerank text

```python
import candding

model = candding.TextEmbedding("BAAI/bge-small-en-v1.5")
docs = model.passage_embed(["Embeddings map text to vectors.", "Rust is a systems language."])
query = model.query_embed(["what do embeddings do"])
print(query @ docs.T)

reranker = candding.TextCrossEncoder("BAAI/bge-reranker-base")
print(reranker.rerank("what do embeddings do", ["Embeddings map text to vectors.", "Rust is a systems language."]))
```

| Platform | Devices |
|---|---|
| Linux x86-64 and aarch64 | CPU |
| macOS on Apple Silicon | CPU and Metal (`device="auto"` picks Metal) |

Wheels serve CPython 3.9 and newer. Models download from the Hugging Face Hub into its standard cache on first use, and `HF_TOKEN` unlocks a gated model.

- Python guide: https://candding.rust-dd.com/docs/python
- Model catalog, with each model's status per device and dtype: https://candding.rust-dd.com/docs/models
- Source: https://github.com/rust-dd/candding

Licensed under Apache-2.0 or MIT, at your option.
