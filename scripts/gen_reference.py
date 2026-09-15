#!/usr/bin/env python3
"""Generate golden reference embeddings for one candding model descriptor."""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata as md
import inspect
import json
import sys
import textwrap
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


def encode(model: SentenceTransformer, texts: list[str], normalize: bool, layer_norm: bool) -> np.ndarray:
    """`layer_norm` is `nomic-embed-text-v1.5`'s card: `F.layer_norm` with no affine parameters over the pooled
    vector, after every `modules.json` module and before normalization. sentence-transformers' own pipeline does
    not perform it, so it happens here, from the descriptor's flag, exactly where candding performs it."""
    if not layer_norm:
        return model.encode(texts, batch_size=8, normalize_embeddings=normalize, convert_to_numpy=True).astype(np.float32)
    raw = model.encode(texts, batch_size=8, normalize_embeddings=False, convert_to_tensor=True)
    raw = torch.nn.functional.layer_norm(raw, normalized_shape=(raw.shape[1],))
    if normalize:
        raw = torch.nn.functional.normalize(raw, p=2, dim=1)
    return raw.float().cpu().numpy().astype(np.float32)


def assert_dtype(model: SentenceTransformer, model_id: str, expected: torch.dtype) -> None:
    """Several repos declare their own `torch_dtype` (fp16 for gte and mxbai, bf16 for Qwen3), and sentence-transformers
    would run the forward pass in it. Force the requested dtype and verify the parameters carry it."""
    dtype = next(model[0].auto_model.parameters()).dtype
    assert dtype == expected, f"{model_id}: expected {expected} parameters, got {dtype}"


def refuse_untrusted_remote_code(model: SentenceTransformer, model_id: str, trusted: bool) -> None:
    """A repository whose `config.json` carries `auto_map` ships its architecture as remote code. Without
    `--trust-remote-code` sentence-transformers does not fail on that: it builds a stock `BertModel` with randomly
    initialised tensors and exits zero, so the fixture would be noise and nothing would say so. Refuse instead, and
    name the environment that can run it. The six jina repositories and the three NomicBERT repositories are the
    catalog entries that declare `auto_map`, so this fires only where it must."""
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

    It changes a vector only for an input with leading or trailing whitespace whose tokenizer keeps it, and ten of
    the 35 catalog tokenizers do: the three jina byte-level BPEs, `google/embeddinggemma-300m`, the three
    Qwen3-Embedding sizes, `intfloat/multilingual-e5-small`, `BAAI/bge-m3` and `Alibaba-NLP/gte-modernbert-base`.
    `jina-embeddings-v2-base-de` is the one that caught this, because it was the first of them whose reference ran
    in the stripping environment: 6 tokens unstripped against 2 stripped, a cosine of 0.7348 apart. The other 25
    fixtures have tokenizers that discard leading and trailing whitespace, so stripping cannot change their tokens
    whichever environment generated them — eight of them (`jina-embeddings-v2-small-en`, `-base-en`, `-base-zh`,
    the three NomicBERT checkpoints and the two GTE `new` checkpoints) record 5.1.2 and the other seventeen 6.0.1.
    Of the ten keepers, the seven generated under 6.0.1 were never stripped; the three jina byte-level BPEs,
    generated under 5.1.2, are the ones this guard exists for. candding replays `tokenizer.json` and never strips,
    so the unstripped form is the one both sides agree on.

    Returns whether a strip was found and removed. The removal is not verified here — a recompiled function has no
    retrievable source — but `assert_pipeline_tokenizes_like_the_published_file` proves it behaviourally on every
    fixture text, which is the stronger check and the one that would have caught the strip in the first place."""
    module = model[0]
    cls = type(module)
    if cls.tokenize.__code__.co_filename.startswith("<"):
        return False  # already rebound in this process; a recompiled function has no source to read back
    source = textwrap.dedent(inspect.getsource(cls.tokenize))
    if STRIP_EXPR not in source:
        return False
    namespace: dict = {}
    exec(  # re-binds one upstream method with one expression removed; dev-only generator
        compile(source.replace(STRIP_EXPR, "[[str(s) for s in col] for col in to_tokenize]"),
                f"<{cls.__name__}.tokenize without the input strip>", "exec"),
        sys.modules[cls.__module__].__dict__,
        namespace,
    )
    cls.tokenize = namespace["tokenize"]
    print(f"{model_id}: removed sentence-transformers {md.version('sentence-transformers')}'s input strip")
    return True


def assert_pipeline_tokenizes_like_the_published_file(
    model: SentenceTransformer, model_id: str, texts: list[str], revision: str | None
) -> None:
    """The pin covers the tokenizer object; this covers everything the pipeline does to a text before the tokenizer
    sees it, and everything the pin does not reach. It is the guard that would have caught the input strip on its own,
    and it fails loudly rather than writing a fixture whose vectors disagree with a faithful replay of
    `tokenizer.json`.

    It compares against a **fresh** tokenizer read from the published file rather than against the pinned runtime
    object, so it also covers the one stage the pin does not touch: the model itself, its vocabulary and merges. The
    fresh copy needs the pipeline's truncation applied to it and its own padding turned off, or every model with a
    `max_seq_length` below the `long` fixture's length, and every published file that declares padding, would report a
    difference the pipeline did not cause."""
    ondisk = HfTokenizer.from_file(hf_hub_download(model_id, "tokenizer.json", revision=revision))
    ondisk.enable_truncation(model.max_seq_length)
    ondisk.no_padding()
    for text in texts:
        through_pipeline = model[0].tokenize([text])["input_ids"][0].tolist()
        published = ondisk.encode(text).ids
        if through_pipeline == published:
            continue
        at = next(
            (i for i, (a, b) in enumerate(zip(through_pipeline, published)) if a != b),
            min(len(through_pipeline), len(published)),
        )
        raise AssertionError(
            f"{model_id}: the pipeline altered a text before tokenizing it — {len(through_pipeline)} ids against the "
            f"published tokenizer's {len(published)}, first differing at index {at} "
            f"({through_pipeline[at:at + 1]} against {published[at:at + 1]}) for {text!r}. The reference would not "
            f"match a replay of tokenizer.json."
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
    the catalog ids registered when that sweep ran found no other difference in token ids: the three Qwen3-Embedding
    repositories differ in `ByteLevel(trim_offsets)`, which moves offsets rather than tokens and leaves their
    references untouched. Every fixture generated since records its own two flags, so a model's own `meta.json`
    answers this for it rather than a count in a docstring. The four multilingual jina repositories name
    `RobertaTokenizer` in `tokenizer_config.json` and publish `vocab.json`, which is the shape a slow-tokenizer
    rebuild would be assembled from, and sentence-transformers builds `RobertaTokenizerFast` from the published file
    instead, so both of their stages match it; `small-en` and `base-en` name `BertTokenizer` over a `vocab.txt`.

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
    assert_pipeline_tokenizes_like_the_published_file(model, desc["id"], texts, args.revision)
    layer_norm = desc.get("layer_norm_after_pooling", False)
    raw = encode(model, texts, desc["normalize"], layer_norm)
    query = encode(model, [apply(desc["query_template"], desc["default_instruction"], t) for t in texts], desc["normalize"], layer_norm)
    passage = encode(model, [apply(desc["passage_template"], None, t) for t in texts], desc["normalize"], layer_norm)

    left = encode(model, [p["a"] for p in sts], True, layer_norm)
    right = encode(model, [p["b"] for p in sts], True, layer_norm)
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
        "layer_norm_after_pooling": layer_norm,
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
