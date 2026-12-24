#!/usr/bin/env python3
"""Write every catalog repository's files at `main` and what huggingface_hub's `filter_repo_objects` selects from
them, plus random pattern and path cases, for `candding/tests/hub_patterns.rs`."""

import argparse
import json
import random
from importlib import metadata
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.utils import filter_repo_objects

OUT = Path(__file__).resolve().parent.parent / "candding" / "tests" / "fixtures" / "hub_patterns.json"
BASE = ["*.json", "*.safetensors", "1_Pooling/*", "*_Dense/*"]
PATTERN_LISTS = {
    "safetensors": BASE,
    "pickle": BASE + ["pytorch_model.bin", "sparse_linear.pt", "colbert_linear.pt"],
    "npy": BASE + ["*.npy", "*.vocab", "stopwords.txt"],
    "gguf": ["Qwen3-Embedding-0.6B-Q8_0.gguf"],
    "directories": ["1_Pooling/", "*_Dense/", "onnx/"],
    "case_swapped": ["*.JSON", "*.SafeTensors", "1_pooling/*", "*_dense/*", "PYTORCH_MODEL.BIN"],
}
SEED = 20261002
CASES = 3000
PATTERN_ALPHABET = "aAb/.-!*?[]\\"
PATH_ALPHABET = "aAb/.-![]\\"


def repositories(catalog: dict) -> list[str]:
    sections = ("dense", "sparse", "multi_vector", "rerank")
    ids = {entry["id"] for section in sections for entry in catalog[section]}
    ids |= {entry["head_source"] for entry in catalog["sparse"] if entry.get("head_source")}
    return sorted(ids)


def select(patterns: list[str], files: list[str]) -> list[str]:
    return list(filter_repo_objects(files, allow_patterns=patterns))


def text(rng: random.Random, alphabet: str, longest: int) -> str:
    return "".join(rng.choice(alphabet) for _ in range(rng.randint(0, longest)))


def derived_path(rng: random.Random, pattern: str) -> str:
    """A path built from the pattern itself, so that many cases match; swapping its case undoes most of them."""
    out = []
    for c in pattern:
        if c == "*":
            out.append(text(rng, PATH_ALPHABET, 3))
        elif c == "?":
            out.append(rng.choice(PATH_ALPHABET))
        else:
            out.append(c)
    return "".join(out)


def synthetic_cases() -> list[list]:
    rng = random.Random(SEED)
    cases = []
    for i in range(CASES):
        pattern = text(rng, PATTERN_ALPHABET, 8)
        if i % 3 == 0:
            path = text(rng, PATH_ALPHABET, 8)
        else:
            path = derived_path(rng, pattern)
            path = path.swapcase() if i % 3 == 2 else path
        cases.append([pattern, path, bool(select([pattern], [path]))])
    return cases


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", required=True, type=Path)
    args = parser.parse_args()
    catalog = json.loads(args.catalog.read_text())
    api = HfApi(token=False)
    rows = []
    for repo_id in repositories(catalog):
        sha = api.model_info(repo_id, revision="main").sha
        files = sorted(api.list_repo_files(repo_id, revision=sha))
        selected = {name: select(patterns, files) for name, patterns in PATTERN_LISTS.items()}
        rows.append({"id": repo_id, "sha": sha, "files": files, "selected": selected})
        print(f"{repo_id}: {len(files)} files at {sha}", flush=True)
    cases = synthetic_cases()
    header = {
        "generated_by": "scripts/hub_patterns_fixture.py",
        "huggingface_hub": metadata.version("huggingface_hub"),
        "revision": "main",
        "pattern_lists": PATTERN_LISTS,
    }
    repositories_json = ",\n".join(json.dumps(row) for row in rows)
    cases_json = ",\n".join(json.dumps(case) for case in cases)
    OUT.write_text(
        json.dumps(header)[:-1]
        + ', "repositories": [\n'
        + repositories_json
        + '\n], "cases": [\n'
        + cases_json
        + "\n]}\n"
    )
    matching = sum(case[2] for case in cases)
    print(f"wrote {OUT}: {len(rows)} repositories, {len(cases)} cases ({matching} matching)")


if __name__ == "__main__":
    main()
