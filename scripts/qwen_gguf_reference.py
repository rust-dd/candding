# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = ["gguf==0.19.0", "huggingface-hub==0.27.1", "numpy==1.25.2", "safetensors==0.5.2"]
# ///
"""Generate Qwen's Q8_0 embeddings with the llama-embedding executable from llama.cpp."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import gguf
import numpy as np
from huggingface_hub import hf_hub_download
from safetensors.numpy import load_file, save_file

MODEL = "Qwen/Qwen3-Embedding-0.6B-GGUF"
REVISION = "370f27d7550e0def9b39c1f16d3fbaa13aa67728"
FILENAME = "Qwen3-Embedding-0.6B-Q8_0.gguf"
SHA256 = "06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439"
INSTRUCTION = (
    "Given a web search query, retrieve relevant passages that answer the query"
)
FIXTURES = Path(__file__).resolve().parents[1] / "candding/tests/fixtures"


def reference(binary, weights, texts):
    separator = "<#candding-sequence#>"
    assert all(separator not in text for text in texts)
    result = subprocess.run(
        [
            binary,
            "--model",
            str(weights),
            "--device",
            "none",
            "--gpu-layers",
            "0",
            "--no-warmup",
            "--pooling",
            "last",
            "--ctx-size",
            "8192",
            "--batch-size",
            "2048",
            "--ubatch-size",
            "2048",
            "--threads",
            "4",
            "--threads-batch",
            "4",
            "--embd-normalize",
            "2",
            "--embd-output-format",
            "array",
            "--no-escape",
            "--embd-separator",
            separator,
            "--prompt",
            separator.join(texts),
        ],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    values = np.asarray(json.loads(result.stdout), dtype=np.float32)
    assert values.shape == (len(texts), 1024) and np.isfinite(values).all(), (
        values.shape
    )
    np.testing.assert_allclose(np.linalg.norm(values, axis=1), 1.0, atol=1e-5)
    return values


def eos_with_float_activations(path):
    """One token has attention probability one in every head, so only V and O contribute."""
    reader = gguf.GGUFReader(path)
    tensors = {tensor.name: tensor for tensor in reader.tensors}

    def field(key):
        return reader.get_field(key).contents()

    eps = np.float32(field("qwen3.attention.layer_norm_rms_epsilon"))
    kv_heads = field("qwen3.attention.head_count_kv")
    repeats = field("qwen3.attention.head_count") // kv_heads
    eos = field("tokenizer.ggml.eos_token_id")
    tokens = tensors["token_embd.weight"]
    hidden = gguf.dequantize(tokens.data[eos : eos + 1], tokens.tensor_type)[0]

    def norm(name, x):
        return x / np.sqrt(np.mean(x * x) + eps) * tensors[name].data

    def project(name, x):
        tensor = tensors[name]
        return gguf.dequantize(tensor.data, tensor.tensor_type) @ x

    for index in range(field("qwen3.block_count")):
        prefix = f"blk.{index}."
        x = norm(prefix + "attn_norm.weight", hidden)
        values = project(prefix + "attn_v.weight", x).reshape(kv_heads, -1)
        hidden += project(
            prefix + "attn_output.weight", values.repeat(repeats, axis=0).ravel()
        )
        x = norm(prefix + "ffn_norm.weight", hidden)
        gate = project(prefix + "ffn_gate.weight", x)
        gate = gate / (1 + np.exp(-gate))
        hidden += project(
            prefix + "ffn_down.weight", gate * project(prefix + "ffn_up.weight", x)
        )
    hidden = norm("output_norm.weight", hidden)
    return hidden / np.linalg.norm(hidden)


def comparison(a, b):
    return {
        "cosine": float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))),
        "max_abs": float(np.max(np.abs(a - b))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="llama-embedding")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "--output", type=Path, default=FIXTURES / MODEL.replace("/", "__")
    )
    args = parser.parse_args()
    path = Path(
        hf_hub_download(
            MODEL,
            FILENAME,
            revision=REVISION,
            token=False,
            local_files_only=args.offline,
        )
    )
    with path.open("rb") as weights:
        assert hashlib.file_digest(weights, "sha256").hexdigest() == SHA256
    version = subprocess.run(
        [args.binary, "--version"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=True,
    )
    build = next(
        line.strip()
        for line in version.stdout.splitlines()
        if line.startswith("version:")
    )
    inputs = json.loads((FIXTURES / "inputs.json").read_text())["items"]
    texts = [item["text"] for item in inputs]
    rows = {
        "raw": reference(args.binary, path, texts),
        "query": reference(
            args.binary,
            path,
            [f"Instruct: {INSTRUCTION}\nQuery:{text}" for text in texts],
        ),
    }
    source = FIXTURES / "Qwen__Qwen3-Embedding-0.6B"
    fp32 = load_file(source / "reference.safetensors")
    drift = {}
    for mode, vectors in rows.items():
        correct = fp32[mode]
        cosine = np.einsum("ij,ij->i", vectors, correct) / (
            np.linalg.norm(vectors, axis=1) * np.linalg.norm(correct, axis=1)
        )
        drift[mode] = {
            "minimum_cosine": float(cosine.min()),
            "max_abs": float(np.abs(vectors - correct).max()),
        }
    empty = texts.index("")
    query_alone = reference(args.binary, path, [f"Instruct: {INSTRUCTION}\nQuery:"])[0]
    eos_float = eos_with_float_activations(path)
    args.output.mkdir(parents=True, exist_ok=True)
    save_file(
        {**rows, "query_empty_alone": query_alone, "raw_eos_float": eos_float},
        args.output / "q8_0.safetensors",
    )
    meta = {
        "model_id": MODEL,
        "revision": REVISION,
        "filename": FILENAME,
        "sha256": SHA256,
        "reference": build,
        "device": "cpu",
        "quantization": "Q8_0",
        "pooling": "last",
        "dimension": 1024,
        "fp32_model": "Qwen/Qwen3-Embedding-0.6B",
        "fp32_revision": json.loads((source / "meta.json").read_text())["commit"],
        "fp32_drift": drift,
        "empty_input_controls": {
            "raw_eos_float": {
                "reference": "gguf==0.19.0 Q8_0 dequantization, NumPy F32 projections and single-token attention",
                "against_llama_cpp": comparison(eos_float, rows["raw"][empty]),
                "against_fp32": comparison(eos_float, fp32["raw"][empty]),
            },
            "query_empty_alone": {
                "reference": "llama.cpp with the formatted empty query in a one-sequence batch",
                "against_llama_cpp_batch": comparison(
                    query_alone, rows["query"][empty]
                ),
                "against_fp32": comparison(query_alone, fp32["query"][empty]),
            },
        },
    }
    (args.output / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(drift, indent=2))


if __name__ == "__main__":
    main()
