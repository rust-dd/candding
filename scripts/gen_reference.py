#!/usr/bin/env python3
"""Generate golden reference embeddings for one candding model descriptor."""

from __future__ import annotations

import argparse
import datetime as dt
import inspect
import sys
import textwrap
import importlib.metadata as md
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import HfApi, hf_hub_download
from safetensors.numpy import save_file
from scipy.stats import spearmanr
from sentence_transformers import SentenceTransformer
from tokenizers import Tokenizer as HfTokenizer

FIXTURES = Path(__file__).resolve().parent.parent / "candding" / "tests" / "fixtures"
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}


def apply(template: str | None, instruction: str | None, text: str) -> str:
    if template is None:
        return text
    return template.replace("{instruction}", instruction or "").replace("{text}", text)


def encode(model: SentenceTransformer, texts: list[str], normalize: bool) -> np.ndarray:
    return model.encode(texts, batch_size=8, normalize_embeddings=normalize, convert_to_numpy=True).astype(np.float32)


def assert_dtype(model: SentenceTransformer, model_id: str, expected: torch.dtype) -> None:
    """Several repos declare their own `torch_dtype` (fp16 for gte and mxbai, bf16 for Qwen3), and sentence-transformers
    would run the forward pass in it. Force the requested dtype and verify the parameters carry it."""
    dtype = next(model[0].auto_model.parameters()).dtype
    assert dtype == expected, f"{model_id}: expected {expected} parameters, got {dtype}"


def refuse_untrusted_remote_code(model: SentenceTransformer, model_id: str, trusted: bool) -> None:
    """A repository whose `config.json` carries `auto_map` ships its architecture as remote code. Without
    `--trust-remote-code` sentence-transformers does not fail on that: it builds a stock `BertModel` with randomly
    initialised tensors and exits zero, so the fixture would be noise and nothing would say so. Refuse instead, and
    name the environment that can run it. No repository in the catalog declares `auto_map`, so this fires only where
    it must."""
    if trusted or not getattr(model[0].auto_model.config, "auto_map", None):
        return
    raise SystemExit(
        f"{model_id} ships its architecture as remote code, and this run did not trust it: the loaded model is a "
        f"{type(model[0].auto_model).__name__} with randomly initialised weights. Generate it through "
        "`just golden-remote <id> <architecture> <code-revision>`, which runs the scripts/remote-code project."
    )


def assert_architecture(model: SentenceTransformer, model_id: str, expected: str) -> None:
    """When a repository's remote code cannot be imported, sentence-transformers does not raise: it builds the
    stock architecture the config names, with every tensor the checkpoint does not supply randomly initialized,
    and encodes finite vectors from it. Measured on both 6.0.1 and 5.1.2: twenty-five newly initialized tensors
    for `jinaai/jina-embeddings-v2-small-en`. The loaded class is the only signal that separates that from the
    real model, so it is checked before anything is encoded or written."""
    actual = type(model[0].auto_model).__name__
    assert actual == expected, (
        f"{model_id}: expected a {expected}, got {actual}; sentence-transformers silently builds the stock "
        "architecture with randomly initialized tensors when the repository's remote code cannot be imported"
    )


def state(component: object | None) -> object | None:
    """A tokenizer stage's comparable form, or `None` when the stage is absent on that side."""
    return None if component is None else component.__getstate__()


def pin_stage(backend: HfTokenizer, ondisk: HfTokenizer, model_id: str, stage: str) -> bool:
    """Pins one stage to the published `tokenizer.json` and reports whether the runtime form differed from it, which
    is what decides whether a fixture's vectors depend on the pin; see `pin_tokenizer`. Absent on either side counts
    as a form, so a removed runtime stage is a difference too."""
    published = getattr(ondisk, stage)
    differed = state(getattr(backend, stage)) != state(published)
    setattr(backend, stage, published)
    assert state(getattr(backend, stage)) == state(published), f"{stage} pin did not take effect"
    print(f"{model_id}: {stage} pinned to on-disk tokenizer.json (runtime differed: {differed})")
    return differed


STRIP_EXPR = "[[str(s).strip() for s in col] for col in to_tokenize]"


def disable_input_strip(model: SentenceTransformer, model_id: str) -> bool:
    """Removes the input `.strip()` from `Transformer.tokenize`, which sentence-transformers 5.x applies to every text
    and 6.x does not. The two reference environments run different major versions — `scripts` is on 6.x and
    `scripts/remote-code` is pinned to 5.1.2, because 6.x requires transformers 5 and the repositories that need this
    project publish remote code that does not run under it — so without this the same input would produce two
    different references depending on which environment generated it.

    It changes a vector only for an input with leading or trailing whitespace whose tokenizer keeps it, which in this
    catalog is `jinaai/jina-embeddings-v2-base-de`'s byte-level BPE on the whitespace-only fixture: 6 tokens
    unstripped against 2 stripped, a cosine of 0.7348 apart. candding replays `tokenizer.json` and never strips, and
    the current sentence-transformers release does not either, so the unstripped form is the one both agree on.

    Returns whether a strip was found and removed. The removal is not verified here — a recompiled function has no
    retrievable source — but `assert_pipeline_tokenizes_like_the_published_file` proves it behaviourally on every
    fixture text, which is the stronger check and the one that would have caught the strip in the first place."""
    module = model[0]
    cls = type(module)
    source = textwrap.dedent(inspect.getsource(cls.tokenize))
    if STRIP_EXPR not in source:
        return False
    namespace: dict = {}
    exec(  # noqa: S102 - re-binding one upstream method with one expression removed
        compile(source.replace(STRIP_EXPR, "[[str(s) for s in col] for col in to_tokenize]"),
                f"<{cls.__name__}.tokenize without the input strip>", "exec"),
        sys.modules[cls.__module__].__dict__,
        namespace,
    )
    cls.tokenize = namespace["tokenize"]
    print(f"{model_id}: removed sentence-transformers {md.version('sentence-transformers')}'s input strip")
    return True


def assert_pipeline_tokenizes_like_the_published_file(model: SentenceTransformer, model_id: str, texts: list[str]) -> None:
    """The pin covers the tokenizer object; this covers everything the pipeline does to a text before the tokenizer
    sees it. It is the guard that would have caught the input strip on its own, and it fails loudly rather than
    writing a fixture whose vectors disagree with a faithful replay of `tokenizer.json`."""
    backend = model.tokenizer.backend_tokenizer if hasattr(model.tokenizer, "backend_tokenizer") else model.tokenizer._tokenizer
    for text in texts:
        through_pipeline = model[0].tokenize([text])["input_ids"][0].tolist()
        published = backend.encode(text).ids
        assert through_pipeline == published, (
            f"{model_id}: the pipeline altered a text before tokenizing it — {len(through_pipeline)} ids "
            f"against the published tokenizer's {len(published)} for {text!r}. The reference would not match a "
            f"replay of tokenizer.json."
        )


def pin_tokenizer(model: SentenceTransformer, model_id: str, revision: str | None) -> tuple[bool, bool]:
    """sentence-transformers rebuilds the tokenizer from the repository's other files, and the result can differ from
    the published `tokenizer.json` in two places. The normalizer gains `Lowercase` when `sentence_bert_config.json`
    says `do_lower_case: true` (all four bge repositories do). The pre-tokenizer gains a `WhitespaceSplit` in front of
    `Metaspace` for some SentencePiece repositories (multilingual-e5-small), which changes any input whose normalized
    form ends in whitespace: the published tokenizer keeps a trailing `_` token that the runtime form drops, so
    `" x "` keeps a trailing token the runtime form drops, and a whitespace-only input becomes one token rather than
    none. candding replays `tokenizer.json`, so both are pinned to it. Both
    `intfloat/multilingual-e5-small` and `BAAI/bge-m3` publish a bare `Metaspace` and are rebuilt this way. A sweep of
    all 27 catalog ids found no other difference in token ids: the three Qwen3-Embedding repositories differ in
    `ByteLevel(trim_offsets)`, which moves offsets rather than tokens and leaves their references untouched, and the
    four jina repositories name `RobertaTokenizer` in `tokenizer_config.json` while sentence-transformers builds
    `RobertaTokenizerFast` from the published file, so both of their stages match it.

    Returns one flag per stage, which `meta.json` records, so a fixture says whether it depended on the pin rather
    than only that the generator ran one."""
    ondisk_path = hf_hub_download(model_id, "tokenizer.json", revision=revision)
    ondisk = HfTokenizer.from_file(ondisk_path)
    tok = model.tokenizer
    backend = tok.backend_tokenizer if hasattr(tok, "backend_tokenizer") else tok._tokenizer
    return (
        pin_stage(backend, ondisk, model_id, "normalizer"),
        pin_stage(backend, ondisk, model_id, "pre_tokenizer"),
    )


def token_count(model: SentenceTransformer, text: str) -> int:
    """Tokens the reference model sees, special tokens included, truncated like candding truncates."""
    return len(model.tokenizer(text, truncation=True, max_length=model.max_seq_length)["input_ids"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--descriptor", required=True, help="JSON from `candding describe <id> --json`")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="float32", help="bfloat16 only for models whose fp32 weights do not fit")
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--trust-remote-code", action="store_true", help="execute the repository's own modelling code; requires --architecture")
    parser.add_argument("--architecture", default=None, help="the class name model[0].auto_model must have after the load")
    parser.add_argument("--code-revision", default=None, help="commit of the repository auto_map points at, recorded in meta.json")
    args = parser.parse_args()
    if args.trust_remote_code and not args.architecture:
        parser.error("--trust-remote-code requires --architecture: a repository whose remote code fails to import falls back to a stock architecture with randomly initialized tensors and encodes without erroring")
    if args.code_revision is not None and not args.trust_remote_code:
        parser.error("--code-revision requires --trust-remote-code: transformers drops the pin when no remote code is loaded, and meta.json would record a revision nothing read")
    desc = json.loads(Path(args.descriptor).read_text())
    items = json.loads((FIXTURES / "inputs.json").read_text())["items"]
    sts = json.loads((FIXTURES / "stsb_mini.json").read_text())

    torch.manual_seed(0)
    model_kwargs: dict[str, object] = {"dtype": DTYPES[args.dtype]}
    config_kwargs: dict[str, object] = {}
    if args.code_revision is not None:
        # sentence-transformers builds the config through its own AutoConfig call, so pinning the modelling module
        # alone would leave the config class resolving at the implementation repository's default branch.
        model_kwargs["code_revision"] = args.code_revision
        config_kwargs["code_revision"] = args.code_revision
    model = SentenceTransformer(
        desc["id"],
        device=args.device,
        revision=args.revision,
        trust_remote_code=args.trust_remote_code,
        model_kwargs=model_kwargs,
        config_kwargs=config_kwargs,
    )
    refuse_untrusted_remote_code(model, desc["id"], args.trust_remote_code)
    if args.architecture is not None:
        assert_architecture(model, desc["id"], args.architecture)
    assert_dtype(model, desc["id"], DTYPES[args.dtype])
    normalizer_differed, pre_tokenizer_differed = pin_tokenizer(model, desc["id"], args.revision)
    disable_input_strip(model, desc["id"])
    model.max_seq_length = desc["default_max_length"]

    texts = [item["text"] for item in items]
    assert_pipeline_tokenizes_like_the_published_file(model, desc["id"], texts)
    raw = encode(model, texts, desc["normalize"])
    query = encode(model, [apply(desc["query_template"], desc["default_instruction"], t) for t in texts], desc["normalize"])
    passage = encode(model, [apply(desc["passage_template"], None, t) for t in texts], desc["normalize"])

    left = encode(model, [p["a"] for p in sts], True)
    right = encode(model, [p["b"] for p in sts], True)
    spearman = float(spearmanr((left * right).sum(axis=1), [p["score"] for p in sts]).statistic)

    long_text = next(item["text"] for item in items if item["name"] == "long")
    commit = HfApi().model_info(desc["id"], revision=args.revision).sha

    out = FIXTURES / desc["id"].replace("/", "__")
    out.mkdir(parents=True, exist_ok=True)
    save_file({"raw": raw, "query": query, "passage": passage}, str(out / "reference.safetensors"))
    meta = {
        "model_id": desc["id"],
        "revision": args.revision or "main",
        "commit": commit,
        "code_revision": args.code_revision,
        "dim": int(raw.shape[1]),
        "pooling": desc["pooling"],
        "normalize": desc["normalize"],
        "max_length": desc["default_max_length"],
        "n_inputs": len(texts),
        "sts_spearman": spearman,
        "dtype": args.dtype,
        "device": args.device,
        "empty_tokens": token_count(model, ""),
        "long_tokens": token_count(model, long_text),
        "tokenizer_normalizer_differed": normalizer_differed,
        "tokenizer_pre_tokenizer_differed": pre_tokenizer_differed,
        "generated": dt.date.today().isoformat(),
        "versions": {k: md.version(k) for k in ("sentence-transformers", "transformers", "torch", "safetensors")},
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {out} dim={raw.shape[1]} dtype={args.dtype} device={args.device} sts_spearman={spearman:.4f}")


if __name__ == "__main__":
    main()
