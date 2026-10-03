import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "candding" / "tests" / "fixtures"
INPUTS = {item["name"]: item["text"] for item in json.loads((FIXTURES / "inputs.json").read_text("utf-8"))["items"]}
TEXTS = list(INPUTS.values())
SHORT_TEXTS = [text for name, text in INPUTS.items() if name != "long"]


def rust(kind, model="", texts=(), query=""):
    """The Rust side of a parity test, from candding-cli's `py_parity` example."""
    request = json.dumps({"kind": kind, "model": model, "texts": list(texts), "query": query})
    command = ["cargo", "run", "--quiet", "--package", "candding-cli", "--example", "py_parity"]
    done = subprocess.run(command, input=request, capture_output=True, text=True, cwd=ROOT, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def bits(values):
    """float32 bit patterns, as `py_parity` prints them, so equality is exact."""
    return np.asarray(values, dtype=np.float32).view(np.uint32).ravel().tolist()


def read_safetensors(path):
    data = path.read_bytes()
    size = int.from_bytes(data[:8], "little")
    body = data[8 + size :]
    tensors = {}
    for name, info in json.loads(data[8 : 8 + size]).items():
        if name != "__metadata__":
            assert info["dtype"] == "F32", (name, info["dtype"])
            start, end = info["data_offsets"]
            tensors[name] = np.frombuffer(body[start:end], dtype="<f4").reshape(info["shape"])
    return tensors
