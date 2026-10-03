# candding

Run dense, sparse, multi-vector and reranking models from Python on Rust's candle, with no ONNX runtime. Every model in the catalog is checked against its reference implementation, and every result comes back as a NumPy array.

```bash
pip install candding
```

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
