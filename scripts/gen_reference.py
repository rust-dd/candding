#!/usr/bin/env python3
"""Generate golden reference embeddings for one candding model descriptor."""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import hashlib
import importlib.metadata as md
import inspect
import json
import math
import re
import string
import sys
import tempfile
import textwrap
import time
import unicodedata
from pathlib import Path

import mmh3
import numpy as np
import torch
from huggingface_hub import HfApi, hf_hub_download
from py_rust_stemmers import SnowballStemmer
from safetensors import safe_open
from safetensors.numpy import save_file
from scipy.stats import spearmanr
from sentence_transformers import SentenceTransformer, SparseEncoder
from tokenizers import AddedToken as HfAddedToken
from tokenizers import Tokenizer as HfTokenizer
from transformers import AddedToken, AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

FIXTURES = Path(__file__).resolve().parent.parent / "candding" / "tests" / "fixtures"
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}
# The dtypes `run_rerank` measures the reference's own half-precision deviation at, apart from the `--dtype` choices.
RERANK_HALF_DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16}
SPARSE_HEADS = {"splade_mlm", "m3_linear", "splade_tied", "mini_coil", "bm42"}
MULTI_VECTOR_HEADS = {"m3_colbert", "stanford_colbert", "jina_colbert"}
RERANK_HEADS = {"bert_pooler", "roberta_classification_head", "logit_score"}


def apply(template: str | None, instruction: str | None, text: str) -> str:
    if template is None:
        return text
    return template.replace("{instruction}", instruction or "").replace("{text}", text)


def encode(model: SentenceTransformer, texts: list[str], normalize: bool, layer_norm: bool) -> np.ndarray:
    """`layer_norm` is nomic-embed-text-v1.5's card step, an affine-free layer norm between pooling and normalization
    that sentence-transformers does not run."""
    if not layer_norm:
        return model.encode(texts, batch_size=8, normalize_embeddings=normalize, convert_to_numpy=True).astype(np.float32)
    raw = model.encode(texts, batch_size=8, normalize_embeddings=False, convert_to_tensor=True)
    raw = torch.nn.functional.layer_norm(raw, normalized_shape=(raw.shape[1],))
    if normalize:
        raw = torch.nn.functional.normalize(raw, p=2, dim=1)
    return raw.float().cpu().numpy().astype(np.float32)


def assert_dtype(model: SentenceTransformer, model_id: str, expected: torch.dtype) -> None:
    """Some repositories declare their own `torch_dtype`, which sentence-transformers would otherwise run in."""
    dtype = next(model[0].auto_model.parameters()).dtype
    assert dtype == expected, f"{model_id}: expected {expected} parameters, got {dtype}"


def refuse_untrusted_remote_code(model: SentenceTransformer, model_id: str, trusted: bool) -> None:
    """Without `--trust-remote-code` an `auto_map` repository loads with random tensors and still exits 0."""
    if trusted or not getattr(model[0].auto_model.config, "auto_map", None):
        return
    raise SystemExit(
        f"{model_id} ships its architecture as remote code, and this run did not trust it: the loaded model is a "
        f"{type(model[0].auto_model).__name__} with randomly initialised weights. Generate it through "
        "`just golden-remote <id> <architecture> <code-revision>`, which runs the scripts/remote-code project."
    )


def assert_architecture(model: SentenceTransformer, model_id: str, expected: str) -> None:
    """Unimportable remote code silently falls back to the stock architecture, so the loaded class is checked first."""
    actual = type(model[0].auto_model).__name__
    assert actual == expected, (
        f"{model_id}: expected a {expected}, got {actual}; sentence-transformers silently builds the stock "
        "architecture with randomly initialized tensors when the repository's remote code cannot be imported"
    )


def state(component: object | None) -> object | None:
    return None if component is None else component.__getstate__()


def pin_stage(backend: HfTokenizer, ondisk: HfTokenizer, model_id: str, stage: str) -> bool:
    """Pins one stage to the published `tokenizer.json`; returns whether the runtime one differed, absence included."""
    published = getattr(ondisk, stage)
    differed = state(getattr(backend, stage)) != state(published)
    setattr(backend, stage, published)
    assert state(getattr(backend, stage)) == state(published), f"{stage} pin did not take effect"
    print(f"{model_id}: {stage} pinned to on-disk tokenizer.json (runtime differed: {differed})")
    return differed


STRIP_EXPR = "[[str(s).strip() for s in col] for col in to_tokenize]"


def disable_input_strip(model: SentenceTransformer, model_id: str) -> bool:
    """Removes the input `.strip()` that sentence-transformers 5.x applies and 6.x does not, so both reference
    environments agree with candding, which never strips; returns whether it found one."""
    module = model[0]
    cls = type(module)
    if cls.tokenize.__code__.co_filename.startswith("<"):
        # Already rebound in this process: a recompiled function has no source to read back.
        return False
    source = textwrap.dedent(inspect.getsource(cls.tokenize))
    if STRIP_EXPR not in source:
        return False
    namespace: dict = {}
    # Rebinds one upstream method with one expression removed; dev-only generator.
    exec(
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
    """Fails unless the pipeline encodes every text as a fresh read of the published `tokenizer.json` does."""
    ondisk = HfTokenizer.from_file(hf_hub_download(model_id, "tokenizer.json", revision=revision))
    # Truncated like the pipeline and unpadded, so only a difference the pipeline causes fails.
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
    """sentence-transformers rebuilds the tokenizer, which can gain a `Lowercase` normalizer or a `WhitespaceSplit`
    pre-tokenizer; both are pinned to `tokenizer.json`, and each returned flag says whether that stage differed."""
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


# One sequence at a time: SPLADE's `(batch, seq, vocab)` logits take 477 MiB at batch 8.
SPARSE_BATCH_SIZE = 1


def sparse_dot(a: dict[int, float], b: dict[int, float]) -> float:
    return sum(value * b[key] for key, value in a.items() if key in b)


def to_csr(rows: list[dict[int, float]]) -> dict[str, np.ndarray]:
    """Rows as one CSR column: ascending indices, their values, and cumulative `uint32` row offsets."""
    indices: list[int] = []
    values: list[float] = []
    offsets = [0]
    for row in rows:
        for index, value in sorted(row.items()):
            indices.append(index)
            values.append(value)
        offsets.append(len(indices))
    return {
        "indices": np.asarray(indices, dtype=np.uint32),
        "values": np.asarray(values, dtype=np.float32),
        "offsets": np.asarray(offsets, dtype=np.uint32),
    }


def encode_sparse_splade(
    model: SparseEncoder, texts: list[str], batch_size: int = SPARSE_BATCH_SIZE
) -> list[dict[int, float]]:
    """`SparseEncoder`'s sparse tensor comes back uncoalesced, so it is coalesced before its entries are read."""
    sparse = model.encode(texts, batch_size=batch_size, convert_to_sparse_tensor=True).coalesce()
    rows: list[dict[int, float]] = [dict() for _ in texts]
    doc_index, vocab_index = sparse.indices()
    for doc, vocab, value in zip(doc_index.tolist(), vocab_index.tolist(), sparse.values().tolist()):
        rows[doc][vocab] = value
    return rows


def encode_sparse_splade_tied_rows(model: SparseEncoder, texts: list[str]) -> list[dict[int, float]]:
    """`SparseEncoder` crashes on an empty text alone in its batch (this tokenizer gives it no tokens), so the empty
    text is padded into a batch of two with a companion text and only its own all-zero row is kept."""
    companion = next((t for t in texts if t != ""), None)
    rows: list[dict[int, float]] = []
    for text in texts:
        if text == "":
            if companion is None:
                raise SystemExit(
                    "every fixture text is empty; there is no companion left to pad the empty row against"
                )
            rows.append(encode_sparse_splade(model, [text, companion], batch_size=2)[0])
        else:
            rows.append(encode_sparse_splade(model, [text])[0])
    return rows


def assert_bare_dtype(model_id: str, encoder: torch.nn.Module, expected: torch.dtype) -> None:
    dtype = next(encoder.parameters()).dtype
    assert dtype == expected, f"{model_id}: expected {expected} parameters, got {dtype}"


def assert_bare_architecture(model_id: str, encoder: torch.nn.Module, expected: str, remote: bool = False) -> None:
    """`assert_architecture` for a bare load. With `remote`, the class must also come from the repository's own code,
    since a stock class of the same name loads the files with fresh tensors."""
    actual = type(encoder).__name__
    assert actual == expected, f"{model_id}: expected a {expected}, got {actual}"
    module = type(encoder).__module__
    assert not remote or module.startswith("transformers_modules."), (
        f"{model_id}: the {actual} loaded from {module}, not from the repository's own code under "
        "transformers_modules; a stock class of the same name loads these files with fresh tensors"
    )


def load_m3_sparse_head(model_id: str, hidden_size: int, dtype: torch.dtype, revision: str | None) -> torch.nn.Linear:
    """`sparse_linear.pt` as a bare `Linear`, loaded strictly, since FlagEmbedding's loader silently substitutes a
    random head when a side file is missing; the f16 file is cast to `dtype`."""
    path = Path(hf_hub_download(model_id, "sparse_linear.pt", revision=revision))
    state_dict = torch.load(path, map_location="cpu", weights_only=True)
    on_disk_dtype = state_dict["weight"].dtype
    assert on_disk_dtype == torch.float16, f"{model_id}: sparse_linear.pt is {on_disk_dtype} on disk, expected float16"
    assert state_dict["weight"].shape == (1, hidden_size), (
        f"{model_id}: sparse_linear.pt weight shape {tuple(state_dict['weight'].shape)}, expected (1, {hidden_size})"
    )
    linear = torch.nn.Linear(hidden_size, 1, dtype=on_disk_dtype)
    linear.load_state_dict(state_dict)
    return linear.to(dtype)


def encode_sparse_m3(
    encoder: torch.nn.Module,
    linear: torch.nn.Linear,
    tokenizer,
    texts: list[str],
    max_length: int,
    dropped_ids: set[int],
) -> list[dict[int, float]]:
    """bge-m3's sparse inference branch: `relu(linear(h))` per position, the max per vocabulary id, `dropped_ids` left
    out. `tokenizer` is the published `tokenizer.json`, which `AutoTokenizer` rebuilds with different steps here."""
    rows: list[dict[int, float]] = []
    tokenizer.enable_truncation(max_length=max_length)
    for text in texts:
        ids = tokenizer.encode(text).ids
        input_ids = torch.tensor([ids], dtype=torch.long)
        with torch.inference_mode():
            hidden = encoder(input_ids=input_ids).last_hidden_state
            weights = torch.relu(linear(hidden)).squeeze(0).squeeze(-1).to(torch.float32)
        row: dict[int, float] = {}
        for token_id, weight in zip(ids, weights.tolist()):
            if token_id in dropped_ids or weight <= 0.0:
                continue
            if weight > row.get(token_id, 0.0):
                row[token_id] = weight
        rows.append(row)
    return rows


MINICOIL_SOURCE_ID = "Qdrant/minicoil-v1"
MINICOIL_SOURCE_REVISION = "4a7b05822a7a246d25778508593fff58fe574dfe"
MINICOIL_MATRIX_FILE = "minicoil.triplet.model.npy"
MINICOIL_VOCAB_FILE = "minicoil.triplet.model.vocab"
MINICOIL_STOPWORDS_FILE = "stopwords.txt"
MINICOIL_SPECIALS = {"[CLS]", "[SEP]", "[PAD]", "[UNK]", "[MASK]"}
MINICOIL_GAP = 32_000
MINICOIL_K, MINICOIL_B, MINICOIL_AVG_LEN = 1.2, 0.75, 150.0
MINICOIL_TOKEN_MAX_LENGTH = 40


def minicoil_is_bare_punctuation(word: str) -> bool:
    """fastembed's `get_all_punctuation()` membership: one character in a Unicode `P*` category."""
    return len(word) == 1 and unicodedata.category(word).startswith("P")


def minicoil_clean_split(word: str, stopwords: set[str], stemmer) -> list[str]:
    """fastembed's `clean_words` re-split of an unresolved word: non-word characters become spaces, and each subword
    that passes the same filters survives, returned unstemmed."""
    cleaned = re.sub(r"[^\w\s]", " ", word, flags=re.UNICODE).strip()
    if not cleaned:
        return []
    survivors = []
    for subword in cleaned.split():
        stemmed = stemmer.stem_word(subword)
        if (
            len(stemmed) <= MINICOIL_TOKEN_MAX_LENGTH
            and stemmed not in MINICOIL_SPECIALS
            and stemmed not in stopwords
            and not minicoil_is_bare_punctuation(stemmed)
        ):
            survivors.append(subword)
    return survivors


def minicoil_reconstruct_bpe(tokens: list[str]) -> list[tuple[str, list[int]]]:
    """fastembed's `VocabResolver._reconstruct_bpe`: a `##` token continues the current word."""
    result: list[tuple[str, list[int]]] = []
    acc = ""
    acc_idx: list[int] = []
    for idx, token in enumerate(tokens):
        if token.startswith("##"):
            acc += token[2:]
            acc_idx.append(idx)
        else:
            if acc:
                result.append((acc, acc_idx))
            acc = token
            acc_idx = [idx]
    if acc:
        result.append((acc, acc_idx))
    return result


def minicoil_tf(count: int, doc_len: int) -> float:
    """fastembed's `bm25_tf` at MiniCOIL's own `avg_len=150`, independent of `Qdrant/bm25`'s 256."""
    return count * (MINICOIL_K + 1) / (count + MINICOIL_K * (1 - MINICOIL_B + MINICOIL_B * doc_len / MINICOIL_AVG_LEN))


def encode_sparse_minicoil_row(
    text: str,
    tokenizer,
    encoder: torch.nn.Module,
    matrix: np.ndarray,
    vocab: dict[str, int],
    stem_mapping: dict[str, str],
    stopwords: set[str],
    stemmer,
    shift: int,
    range_size: int,
    max_length: int,
    uniform_weight: bool = False,
) -> dict[int, float]:
    """One row, transcribed from fastembed's `resolve_tokens`, `Encoder.forward` and `SparseVectorConverter` over the
    real encoder, never through fastembed or ONNX; `uniform_weight` is the reference's `is_query`."""
    encoding = tokenizer(text, truncation=True, max_length=max_length, return_tensors="pt")
    with torch.inference_mode():
        hidden = encoder(**encoding).last_hidden_state[0].to(torch.float32).numpy()
    ids = encoding["input_ids"][0].tolist()
    tokens = tokenizer.convert_ids_to_tokens(ids)
    words = minicoil_reconstruct_bpe(tokens)

    recognized: dict[int, dict] = {}
    unrecognized: dict[str, int] = {}
    doc_len = 0

    for word, positions in words:
        if word in MINICOIL_SPECIALS or word in stopwords or minicoil_is_bare_punctuation(word):
            continue
        word_id: int | None = None
        if word in vocab:
            word_id = vocab[word]
        elif word in stem_mapping:
            word_id = vocab.get(stem_mapping[word])
        else:
            stemmed = stemmer.stem_word(word)
            if stemmed in stem_mapping:
                word_id = vocab.get(stem_mapping[stemmed])
        if word_id is not None:
            doc_len += 1
            entry = recognized.setdefault(word_id, {"sum": np.zeros(hidden.shape[1], dtype=np.float32), "tokens": 0, "words": 0})
            for position in positions:
                entry["sum"] += hidden[position]
                entry["tokens"] += 1
            entry["words"] += 1
        else:
            for subword in minicoil_clean_split(word, stopwords, stemmer):
                doc_len += 1
                stem = stemmer.stem_word(subword)
                unrecognized[stem] = unrecognized.get(stem, 0) + 1

    row: dict[int, float] = {}
    for word_id, entry in recognized.items():
        average = entry["sum"] / entry["tokens"]
        activated = np.tanh(average @ matrix[word_id])
        norm = float(np.linalg.norm(activated))
        # The reference's own branch, kept: below 1e-8 the raw `tanh` output, not a divide by the floor.
        normalized = activated if norm < 1e-8 else activated / norm
        tf = 1.0 if uniform_weight else minicoil_tf(entry["words"], doc_len)
        for component, value in enumerate(normalized):
            row[word_id * 4 + component] = float(value) * tf
    for stem, count in unrecognized.items():
        tf = 1.0 if uniform_weight else minicoil_tf(count, doc_len)
        row[shift + abs(mmh3.hash(stem)) % range_size] = tf
    return row


BM42_SPECIALS = MINICOIL_SPECIALS
BM42_ALPHA = 0.5
BM42_STOPWORDS_SOURCE_ID = "Qdrant/all_miniLM_L6_v2_with_attentions"
BM42_STOPWORDS_SOURCE_REVISION = "9695632d760ba609397b32f56fb5b1b870cf92a5"
BM42_STOPWORDS_FILE = "stopwords.txt"


def bm42_is_ascii_punctuation(word: str) -> bool:
    """`Bm42`'s `string.punctuation` membership: a word that is exactly one ASCII punctuation character."""
    return len(word) == 1 and word in string.punctuation


def encode_sparse_bm42_row(
    text: str,
    tokenizer,
    encoder: torch.nn.Module,
    stopwords: set[str],
    stemmer,
    max_length: int,
) -> dict[int, float]:
    """One row from `Bm42._post_process_onnx_output`/`_rescore_vector` over the real encoder's last-layer CLS
    attention, averaged over heads; each stem keeps its largest word weight, rescored as `ln(1 + w) ** alpha`."""
    encoding = tokenizer(text, truncation=True, max_length=max_length, return_tensors="pt")
    with torch.inference_mode():
        output = encoder(**encoding, output_attentions=True)
        last_layer = output.attentions[-1][0].to(torch.float32).numpy()
    pooled = last_layer[:, 0, :].mean(axis=0)
    ids = encoding["input_ids"][0].tolist()
    tokens = tokenizer.convert_ids_to_tokens(ids)
    words = minicoil_reconstruct_bpe(tokens)

    max_token_weight: dict[str, float] = {}
    for word, positions in words:
        if word in BM42_SPECIALS or word in stopwords or bm42_is_ascii_punctuation(word):
            continue
        weight = float(sum(pooled[p] for p in positions))
        stemmed = stemmer.stem_word(word)
        max_token_weight[stemmed] = max(max_token_weight.get(stemmed, 0.0), weight)

    return {
        abs(mmh3.hash(stemmed)): math.log(1.0 + value) ** BM42_ALPHA
        for stemmed, value in max_token_weight.items()
    }


def encode_sparse_bm42_query_row(
    text: str, tokenizer, stopwords: set[str], stemmer, max_length: int
) -> dict[int, float]:
    """`Bm42.query_embed`: no encoder, each unique surviving stem hashed at weight 1.0."""
    encoding = tokenizer(text, truncation=True, max_length=max_length)
    tokens = tokenizer.convert_ids_to_tokens(encoding["input_ids"])
    words = minicoil_reconstruct_bpe(tokens)
    seen: set[str] = set()
    for word, _positions in words:
        if word in BM42_SPECIALS or word in stopwords or bm42_is_ascii_punctuation(word):
            continue
        seen.add(stemmer.stem_word(word))
    return {abs(mmh3.hash(stemmed)): 1.0 for stemmed in seen}


def run_sparse(desc: dict, items: list[dict], sts: list[dict], args: argparse.Namespace) -> None:
    """The `--sparse` branch: writes the `{raw,query,passage}` CSR fixture and `sparse_meta.json`; only `mini_coil`
    and `bm42` compute a separate query column."""
    texts = [item["text"] for item in items]
    long_text = next(item["text"] for item in items if item["name"] == "long")
    left_sts = [pair["a"] for pair in sts]
    right_sts = [pair["b"] for pair in sts]
    gold = [pair["score"] for pair in sts]
    max_length = desc["default_max_length"]

    tokenizer_flags: tuple[bool, bool] | None = None
    if args.head in ("splade_mlm", "splade_tied"):
        # `splade_tied` drives `SparseEncoder` exactly as `splade_mlm` does; only the row encoder differs.
        model_kwargs: dict[str, object] = {"dtype": DTYPES[args.dtype]}
        config_kwargs: dict[str, object] = {}
        if args.code_revision is not None:
            model_kwargs["code_revision"] = args.code_revision
            config_kwargs["code_revision"] = args.code_revision
        model = SparseEncoder(
            desc["id"],
            device=args.device,
            revision=args.revision,
            trust_remote_code=args.trust_remote_code,
            model_kwargs=model_kwargs,
            config_kwargs=config_kwargs,
        )
        refuse_untrusted_remote_code(model, desc["id"], args.trust_remote_code)
        assert_architecture(model, desc["id"], args.architecture)
        assert_dtype(model, desc["id"], DTYPES[args.dtype])
        normalizer_differed, pre_tokenizer_differed = pin_tokenizer(model, desc["id"], args.revision)
        disable_input_strip(model, desc["id"])
        model.max_seq_length = max_length
        assert_pipeline_tokenizes_like_the_published_file(model, desc["id"], texts, args.revision)
        tokenizer_flags = (normalizer_differed, pre_tokenizer_differed)

        rows = (
            encode_sparse_splade_tied_rows(model, texts)
            if args.head == "splade_tied"
            else encode_sparse_splade(model, texts)
        )
        left = encode_sparse_splade(model, left_sts)
        right = encode_sparse_splade(model, right_sts)
        vocab_size = int(model[0].auto_model.config.vocab_size)
        # `config.torch_dtype` is a `torch.dtype` here, whose `str()` carries a `torch.` prefix.
        head_dtype = str(model[0].auto_model.config.torch_dtype).removeprefix("torch.")
        empty_tokens = token_count(model, "")
        long_tokens = token_count(model, long_text)
    elif args.head == "m3_linear":
        encoder = AutoModel.from_pretrained(desc["id"], revision=args.revision, dtype=DTYPES[args.dtype])
        encoder.eval()
        assert_bare_architecture(desc["id"], encoder, args.architecture)
        assert_bare_dtype(desc["id"], encoder, DTYPES[args.dtype])
        tokenizer_path = hf_hub_download(desc["id"], "tokenizer.json", revision=args.revision)
        tokenizer = HfTokenizer.from_file(tokenizer_path)
        dropped_ids: set[int] = set()
        for special_token in ("<s>", "</s>", "<pad>", "<unk>"):
            special_id = tokenizer.token_to_id(special_token)
            assert special_id is not None, f"{desc['id']}: published tokenizer.json has no {special_token!r} token"
            dropped_ids.add(special_id)
        linear = load_m3_sparse_head(desc["id"], encoder.config.hidden_size, DTYPES[args.dtype], args.revision)

        rows = encode_sparse_m3(encoder, linear, tokenizer, texts, max_length, dropped_ids)
        left = encode_sparse_m3(encoder, linear, tokenizer, left_sts, max_length, dropped_ids)
        right = encode_sparse_m3(encoder, linear, tokenizer, right_sts, max_length, dropped_ids)
        vocab_size = int(encoder.config.vocab_size)
        # sparse_linear.pt's on-disk dtype, which `load_m3_sparse_head` asserts.
        head_dtype = "float16"
        tokenizer.enable_truncation(max_length=max_length)
        empty_tokens = len(tokenizer.encode("").ids)
        long_tokens = len(tokenizer.encode(long_text).ids)
    elif args.head == "mini_coil":
        # The jina encoder is remote code; minicoil's files come from a second, pinned repository, never via fastembed.
        model_kwargs: dict[str, object] = {"dtype": DTYPES[args.dtype]}
        if args.code_revision is not None:
            model_kwargs["code_revision"] = args.code_revision
        encoder = AutoModel.from_pretrained(
            desc["id"],
            revision=args.revision,
            trust_remote_code=args.trust_remote_code,
            **model_kwargs,
        )
        encoder.eval()
        assert_bare_architecture(desc["id"], encoder, args.architecture)
        assert_bare_dtype(desc["id"], encoder, DTYPES[args.dtype])
        tokenizer = AutoTokenizer.from_pretrained(desc["id"], revision=args.revision)

        matrix_path = hf_hub_download(MINICOIL_SOURCE_ID, MINICOIL_MATRIX_FILE, revision=MINICOIL_SOURCE_REVISION)
        vocab_path = hf_hub_download(MINICOIL_SOURCE_ID, MINICOIL_VOCAB_FILE, revision=MINICOIL_SOURCE_REVISION)
        stopwords_path = hf_hub_download(
            MINICOIL_SOURCE_ID, MINICOIL_STOPWORDS_FILE, revision=MINICOIL_SOURCE_REVISION
        )
        matrix = np.load(matrix_path, mmap_mode="r")
        vocab_data = json.loads(Path(vocab_path).read_text())
        vocab = {word: idx + 1 for idx, word in enumerate(vocab_data["vocab"])}
        stem_mapping = vocab_data["stem_mapping"]
        stopwords = set(Path(stopwords_path).read_text().splitlines())
        stemmer = SnowballStemmer("english")
        # fastembed's `unknown_words_shift`; `matrix.shape[0]` already counts the reserved id 0.
        shift = (matrix.shape[0] * matrix.shape[2] // MINICOIL_GAP + 2) * MINICOIL_GAP
        range_size = (2**31 - 1) - shift

        def encode_minicoil(texts: list[str], uniform_weight: bool = False) -> list[dict[int, float]]:
            return [
                encode_sparse_minicoil_row(
                    text, tokenizer, encoder, matrix, vocab, stem_mapping, stopwords, stemmer, shift, range_size,
                    max_length, uniform_weight=uniform_weight,
                )
                for text in texts
            ]

        rows = encode_minicoil(texts)
        query_rows = encode_minicoil(texts, uniform_weight=True)
        left = encode_minicoil(left_sts)
        right = encode_minicoil(right_sts)
        vocab_size = int(matrix.shape[0])
        head_dtype = str(matrix.dtype)
        empty_tokens = len(tokenizer("", truncation=True, max_length=max_length)["input_ids"])
        long_tokens = len(tokenizer(long_text, truncation=True, max_length=max_length)["input_ids"])
    elif args.head == "bm42":
        # The plain weights are at `desc["id"]`; the Qdrant repository is ONNX-only and supplies just `stopwords.txt`.
        # `eager` attention, since `sdpa` cannot return the attention weights.
        encoder = AutoModel.from_pretrained(
            desc["id"], revision=args.revision, dtype=DTYPES[args.dtype], attn_implementation="eager"
        )
        encoder.eval()
        assert_bare_architecture(desc["id"], encoder, args.architecture)
        assert_bare_dtype(desc["id"], encoder, DTYPES[args.dtype])
        tokenizer = AutoTokenizer.from_pretrained(desc["id"], revision=args.revision)

        stopwords_path = hf_hub_download(
            BM42_STOPWORDS_SOURCE_ID, BM42_STOPWORDS_FILE, revision=BM42_STOPWORDS_SOURCE_REVISION
        )
        stopwords = set(Path(stopwords_path).read_text().splitlines())
        stemmer = SnowballStemmer("english")

        def encode_bm42(texts: list[str]) -> list[dict[int, float]]:
            return [
                encode_sparse_bm42_row(text, tokenizer, encoder, stopwords, stemmer, max_length)
                for text in texts
            ]

        rows = encode_bm42(texts)
        query_rows = [
            encode_sparse_bm42_query_row(text, tokenizer, stopwords, stemmer, max_length) for text in texts
        ]
        left = encode_bm42(left_sts)
        right = encode_bm42(right_sts)
        vocab_size = int(encoder.config.vocab_size)
        head_dtype = args.dtype
        empty_tokens = len(tokenizer("", truncation=True, max_length=max_length)["input_ids"])
        long_tokens = len(tokenizer(long_text, truncation=True, max_length=max_length)["input_ids"])
    else:
        raise AssertionError(f"unreachable --head {args.head!r}: argparse's choices already restrict it")

    sims = [sparse_dot(left_row, right_row) for left_row, right_row in zip(left, right)]
    spearman = float(spearmanr(sims, gold).statistic)

    distinct_query_heads = ("mini_coil", "bm42")
    rows_by_column = {
        "raw": rows,
        "query": query_rows if args.head in distinct_query_heads else rows,
        "passage": rows,
    }
    csr = {name: to_csr(column_rows) for name, column_rows in rows_by_column.items()}
    tensors = {f"{name}_{key}": array for name, matrix in csr.items() for key, array in matrix.items()}
    commit = HfApi().model_info(desc["id"], revision=args.revision).sha

    # Not `reference.safetensors`/`meta.json`: bge-m3's dense fixture shares this directory.
    out = FIXTURES / desc["id"].replace("/", "__")
    out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out / "sparse.safetensors"))
    meta = {
        "model_id": desc["id"],
        "revision": args.revision or "main",
        "commit": commit,
        "code_revision": args.code_revision,
        "head": args.head,
        "vocab_size": vocab_size,
        "max_length": max_length,
        "n_inputs": len(texts),
        "dtype": args.dtype,
        "device": args.device,
        "head_dtype": head_dtype,
        "nnz": {name: int(len(matrix["values"])) for name, matrix in csr.items()},
        "empty_tokens": empty_tokens,
        "long_tokens": long_tokens,
        "generated": dt.date.today().isoformat(),
        "versions": {k: md.version(k) for k in ("sentence-transformers", "transformers", "torch", "safetensors")},
    }
    if tokenizer_flags is not None:
        meta["tokenizer_normalizer_differed"], meta["tokenizer_pre_tokenizer_differed"] = tokenizer_flags

    # `expected_divergence` is hand-measured and cannot be recomputed here, so it is carried forward, never dropped.
    meta_path = out / "sparse_meta.json"
    if meta_path.exists():
        previous_divergence = json.loads(meta_path.read_text()).get("expected_divergence")
        if previous_divergence:
            meta["expected_divergence"] = previous_divergence
            print(
                f"{desc['id']}: carried over {len(previous_divergence)} expected_divergence row(s) from the "
                "existing sparse_meta.json — this generator cannot compute candding's own side and never "
                "measures this key itself; verify it by hand if the descriptor or tokenizer changed"
            )
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"wrote {out} head={args.head} vocab_size={vocab_size} dtype={args.dtype} device={args.device} "
        f"sts_spearman={spearman:.4f} nnz_raw={meta['nnz']['raw']}"
    )


def load_colbert_linear(model_id: str, dim: int, dtype: torch.dtype, revision: str | None) -> torch.nn.Linear:
    """`colbert_linear.pt` applied as a bare `torch.nn.Linear(dim, dim)` with bias — `load_m3_sparse_head`'s own
    counterpart for this checkpoint's third head, the file the milestone's own facts file measured directly
    (`.superpowers/sdd/phase-4-facts.md` §5.1: `torch.load` on the freshly fetched file, `weight (1024, 1024)
    torch.float16`, `bias (1024,) torch.float16`). Bypasses FlagEmbedding's own loader for the identical reason
    `load_m3_sparse_head` does: `runner.py`'s own guard silently substitutes a randomly initialized head through
    its `else` branch whenever either side file is missing, and this generator's whole purpose is to guarantee the
    head it applies is the published one, not whatever that fallback would produce. `strict=True` (torch's own
    default) on `load_state_dict` fails loudly on a missing, extra or mis-shaped key; the two assertions below are
    a second, explicit line of the same defense, the same shape `load_m3_sparse_head`'s own two take."""
    path = Path(hf_hub_download(model_id, "colbert_linear.pt", revision=revision))
    state_dict = torch.load(path, map_location="cpu", weights_only=True)
    on_disk_dtype = state_dict["weight"].dtype
    assert on_disk_dtype == torch.float16, (
        f"{model_id}: colbert_linear.pt is {on_disk_dtype} on disk, expected float16"
    )
    assert state_dict["weight"].shape == (dim, dim), (
        f"{model_id}: colbert_linear.pt weight shape {tuple(state_dict['weight'].shape)}, expected ({dim}, {dim})"
    )
    assert state_dict["bias"].shape == (dim,), (
        f"{model_id}: colbert_linear.pt bias shape {tuple(state_dict['bias'].shape)}, expected ({dim},)"
    )
    linear = torch.nn.Linear(dim, dim, dtype=on_disk_dtype)
    linear.load_state_dict(state_dict)
    return linear.to(dtype)


def encode_multi_vector_m3(
    encoder: torch.nn.Module, linear: torch.nn.Linear, tokenizer, texts: list[str], max_length: int
) -> list[np.ndarray]:
    """One `(rows, dim)` array per text — `_colbert_embedding`/`_process_colbert_vecs` transcribed by hand
    (the milestone's facts file, section 5.2: `modeling.py:159-171` drops row 0 before the projection runs;
    `m3.py`'s own `_process_colbert_vecs` trims to `tokens_num - 1` real rows and normalizes when
    `normalize_embeddings=True`, this embedder's own default). One text at a time, so there is no padding and no
    attention mask to build — the same shape `encode_sparse_m3` above already takes, and the reference's own
    mask-multiply step is a no-op at batch size 1 (nothing is padded), not a step this function skips by
    oversight. `tokenizer` is loaded from the published `tokenizer.json` the identical way `encode_sparse_m3`'s
    own doc explains, not through `AutoTokenizer.from_pretrained(...)`."""
    rows: list[np.ndarray] = []
    tokenizer.enable_truncation(max_length=max_length)
    for text in texts:
        ids = tokenizer.encode(text).ids
        input_ids = torch.tensor([ids], dtype=torch.long)
        with torch.inference_mode():
            hidden = encoder(input_ids=input_ids).last_hidden_state
            vecs = linear(hidden[:, 1:, :])
            vecs = torch.nn.functional.normalize(vecs, p=2, dim=-1)
        rows.append(vecs.squeeze(0).to(torch.float32).numpy())
    return rows


# `sentence-transformers`'s own sentinel for a document with no real rows to compare against, read directly off
# the installed package (`util/similarity.py:236`), not approximated: both `colbert_score` and
# `colbert_score_sum` below return this, not `0.0`, so a fixture that ever does produce an empty document agrees
# with what `candding::multi_vector::late_interaction_score`'s own `EMPTY_DOCUMENT_SCORE` computes.
_EMPTY_DOCUMENT_SCORE = -1e9


def colbert_score(q_reps: np.ndarray, p_reps: np.ndarray) -> float:
    """`FlagEmbedding`'s own `M3Embedder.colbert_score` (`inference/embedder/encoder_only/m3.py`), transcribed by
    hand (the milestone's facts file, section 5.3): MaxSim — for every query row, the largest dot product against
    any document row — summed and divided by the real query row count, not the plain sum. `q_reps`/`p_reps` are
    plain `(rows, dim)` numpy arrays.

    An empty document (`p_reps.shape[0] == 0`) scores `_EMPTY_DOCUMENT_SCORE`, not `0.0`: `FlagEmbedding` itself
    has no defined behaviour here (`token_scores.max(-1)` over a zero-width axis raises in both numpy and
    `torch`), but `sentence-transformers`'s own `maxsim` — the reference every other checkpoint in this phase
    scores through — does, explicitly, with exactly this sentinel (`_fill_empty_document_scores`,
    `util/similarity.py:236,505-522`), and candding's own `late_interaction_score` matches it
    (`candding/src/multi_vector.rs`) rather than the `0.0` this function used to return here. An empty query
    (`q_reps.shape[0] == 0`) against a real document scores `0.0` instead, checked second: unlike the document
    case, this needs an explicit guard only because of the division below (`token_scores.max(axis=-1).sum()` is
    already `0.0` for a zero-row query, by numpy's own sum-of-empty-array identity; dividing that by
    `q_reps.shape[0]` — also `0` — would otherwise propagate the reference's own `torch.sum([]) / 0`, a `nan`, not
    a number either side of this comparison could use)."""
    if p_reps.shape[0] == 0:
        return _EMPTY_DOCUMENT_SCORE
    if q_reps.shape[0] == 0:
        return 0.0
    token_scores = q_reps @ p_reps.T
    return float(token_scores.max(axis=-1).sum() / q_reps.shape[0])


def to_row_major(rows: list[np.ndarray]) -> dict[str, np.ndarray]:
    """Flattens a list of `(rows_i, dim)` arrays into one `(total_rows, dim)` array plus a cumulative `offsets`
    array (one more entry than the list is long) — the dense-matrix counterpart of `to_csr` above, read back on
    the Rust side the same offset-delimited way."""
    dim = rows[0].shape[1]
    values = np.concatenate(rows, axis=0) if rows else np.zeros((0, dim), dtype=np.float32)
    offsets = np.cumsum([0] + [r.shape[0] for r in rows]).astype(np.uint32)
    return {"values": values.astype(np.float32), "offsets": offsets}


def run_multi_vector(desc: dict, items: list[dict], args: argparse.Namespace) -> None:
    """The `--multi-vector` branch: `--head m3_colbert` runs bge-m3's bare `AutoModel` plus
    `load_colbert_linear`'s hand-applied `torch.nn.Linear`, the identical trap `run_sparse`'s own `m3_linear`
    branch carries a whole section about, for this checkpoint's third head instead of its second. Writes
    `multi_vector.safetensors` (`{raw,query,passage}_{values,offsets}` plus a full `n_inputs × n_inputs` `scores`
    matrix, `scores[i][j]` being input `i` as a query against input `j` as a document) and
    `multi_vector_meta.json`, carrying forward any existing `expected_row_count_divergence` the same way
    `run_sparse` carries forward `expected_divergence` — this function only ever computes the reference side and
    has no way to derive what candding itself returns for a row, so it must never invent that key."""
    texts = [item["text"] for item in items]
    max_length = desc["default_max_length"]

    if args.head in ("stanford_colbert", "jina_colbert"):
        run_stanford_colbert(desc, items, args)
        return
    if args.head != "m3_colbert":
        raise AssertionError(f"unreachable --head {args.head!r} for --multi-vector")

    encoder = AutoModel.from_pretrained(desc["id"], revision=args.revision, dtype=DTYPES[args.dtype])
    encoder.eval()
    assert_bare_architecture(desc["id"], encoder, args.architecture)
    assert_bare_dtype(desc["id"], encoder, DTYPES[args.dtype])
    # Loaded directly from the published `tokenizer.json`, never through `AutoTokenizer.from_pretrained(...)` —
    # the identical correction `run_sparse`'s own `m3_linear` branch and `run_rerank` already apply for this
    # checkpoint's tokenizer family; `encode_sparse_m3`'s own doc has the measured divergence this generator
    # used to carry instead.
    tokenizer_path = hf_hub_download(desc["id"], "tokenizer.json", revision=args.revision)
    tokenizer = HfTokenizer.from_file(tokenizer_path)
    dim = int(encoder.config.hidden_size)
    linear = load_colbert_linear(desc["id"], dim, DTYPES[args.dtype], args.revision)

    rows = encode_multi_vector_m3(encoder, linear, tokenizer, texts, max_length)
    long_text = next(item["text"] for item in items if item["name"] == "long")
    tokenizer.enable_truncation(max_length=max_length)
    empty_tokens = len(tokenizer.encode("").ids)
    long_tokens = len(tokenizer.encode(long_text).ids)

    # bge-m3's own head marks no distinction between a query and a document (the milestone's facts file, section
    # 5.3: no fixed-length query padding, no marker token anywhere in this checkpoint's own pipeline), so all
    # three columns are the identical `rows`, mirroring `run_sparse`'s own treatment of `splade_mlm`/`m3_linear`.
    rows_by_column = {"raw": rows, "query": rows, "passage": rows}
    matrices = {name: to_row_major(column_rows) for name, column_rows in rows_by_column.items()}
    tensors = {f"{name}_{key}": array for name, matrix in matrices.items() for key, array in matrix.items()}

    scores = np.zeros((len(items), len(items)), dtype=np.float32)
    for i, query_reps in enumerate(rows):
        for j, document_reps in enumerate(rows):
            scores[i, j] = colbert_score(query_reps, document_reps)
    tensors["scores"] = scores

    commit = HfApi().model_info(desc["id"], revision=args.revision).sha
    out = FIXTURES / desc["id"].replace("/", "__")
    out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out / "multi_vector.safetensors"))
    meta = {
        "model_id": desc["id"],
        "revision": args.revision or "main",
        "commit": commit,
        "code_revision": args.code_revision,
        "head": args.head,
        "dim": dim,
        "max_length": max_length,
        "n_inputs": len(texts),
        "dtype": args.dtype,
        "device": args.device,
        "head_dtype": "float16",  # colbert_linear.pt's own on-disk dtype; load_colbert_linear asserted it.
        "keeps_cls_row": False,
        "projection_in": dim,
        "projection_out": dim,
        "projection_bias": True,
        "normalize": True,
        "score_reduction": "mean_by_query_length",
        "empty_tokens": empty_tokens,
        "long_tokens": long_tokens,
        "generated": dt.date.today().isoformat(),
        "versions": {k: md.version(k) for k in ("sentence-transformers", "transformers", "torch", "safetensors")},
    }
    meta_path = out / "multi_vector_meta.json"
    if meta_path.exists():
        previous = json.loads(meta_path.read_text()).get("expected_row_count_divergence")
        if previous:
            meta["expected_row_count_divergence"] = previous
            print(
                f"{desc['id']}: carried over {len(previous)} expected_row_count_divergence row(s) from the "
                "existing multi_vector_meta.json — this generator cannot compute candding's own side and never "
                "measures this key itself; verify it by hand if the descriptor or tokenizer changed"
            )
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"wrote {out} head={args.head} dim={dim} dtype={args.dtype} device={args.device} "
        f"rows_raw={len(tensors['raw_values'])} rows_query={len(tensors['query_values'])}"
    )


def load_stanford_linear(
    model_id: str, dtype: torch.dtype, revision: str | None
) -> tuple[torch.nn.Linear, int, int]:
    """`colbert-ir/colbertv2.0` and `answerdotai/answerai-colbert-small-v1` both store their projection at the
    repository root, `linear.weight`, alongside the encoder's own tensors in the same `model.safetensors` — no
    second file, unlike `load_colbert_linear`'s own `colbert_linear.pt`. `_build_stanford_projection`
    (`sentence_transformers/multi_vector_encoder/model.py`, read in full) transcribed by hand: read the tensor,
    infer `(out_features, in_features)` from its own shape (never from a descriptor-supplied number), assert no
    `linear.bias` exists, and build a bias-free `nn.Linear` directly from it. `hf_hub_download` resolves the
    already-cached path (the same file `AutoModel.from_pretrained` already fetched for the encoder) rather than
    downloading a second copy."""
    path = Path(hf_hub_download(model_id, "model.safetensors", revision=revision))
    with safe_open(path, framework="pt", device="cpu") as f:
        weight = f.get_tensor("linear.weight")
        assert "linear.bias" not in f.keys(), (
            f"{model_id}: linear.bias unexpectedly present; both Stanford-ColBERT-style checkpoints publish a "
            "bias-free projection"
        )
    out_features, in_features = weight.shape
    linear = torch.nn.Linear(in_features, out_features, bias=False, dtype=weight.dtype)
    linear.weight.data = weight
    return linear.to(dtype), out_features, in_features


def register_stanford_markers(tokenizer, query_marker: str, doc_marker: str) -> None:
    """`_register_prefix_tokens` transcribed by hand (`.superpowers/sdd/phase-4-facts.md` §1.2): each bare marker
    (no trailing space) becomes a special, non-normalized added token, so prepending it as `f"{marker} "` + text
    tokenizes as one piece rather than shattering across ordinary WordPiece splitting — `[unused0]`/`[unused1]`
    already name a real vocabulary id each, and `add_special_tokens` reuses it rather than allocating a new one
    (measured directly: `tokenizer.vocab_size` is unchanged after this call)."""
    tokenizer.add_special_tokens(
        {
            "additional_special_tokens": [
                AddedToken(query_marker, normalized=False, special=True),
                AddedToken(doc_marker, normalized=False, special=True),
            ]
        }
    )


def assert_transformers_tokenizer_matches_the_published_file(
    model_id: str, tokenizer, query_marker: str, doc_marker: str, texts: list[str], revision: str | None
) -> None:
    """candding replays the published `tokenizer.json` directly through the Rust `tokenizers` crate; this
    generator's own `AutoTokenizer` instance loads the slow, pure-Python implementation instead in this
    environment — measured directly, not assumed: `type(tokenizer).__name__` is `BertTokenizer`, not
    `BertTokenizerFast`, for both Stanford-ColBERT-style checkpoints, even with `use_fast=True` passed explicitly
    to `from_pretrained`. BERT's WordPiece algorithm is deterministic and the two implementations are expected to
    agree, but this asserts it directly on every fixture text with both markers applied, rather than trusting
    that expectation unchecked — the identical discipline `assert_pipeline_tokenizes_like_the_published_file`
    already applies to the dense reference path, transcribed here for a bare `AutoTokenizer` with no
    `SentenceTransformer` pipeline around it.

    `published.no_truncation()` matters for `jinaai/jina-colbert-v2` in a way it never did for either BERT
    checkpoint: that repository's own `tokenizer.json` embeds `"truncation": {"max_length": 300, ...}` (measured
    directly — neither `colbert-ir/colbertv2.0`'s nor `answerdotai/answerai-colbert-small-v1`'s own file embeds
    one), which a bare `Tokenizer.from_file`/`HfTokenizer.from_file` installs the same way `tokenizer.rs`'s own
    doc already documents for an embedded *padding* config. The bare `AutoTokenizer(...)` call two lines below
    applies no truncation at all (`add_special_tokens=True` only), so comparing it against a `published` still
    carrying its own embedded 300-token cap fails on any fixture longer than that for a length reason, not a
    vocabulary or marker-registration one — measured directly on this checkpoint's own `long` fixture, which is
    long enough to expose it. candding's own `TextTokenizer` never trusts a published file's embedded truncation
    either way (`tokenizer.rs`'s `from_file_with_strategy` always calls its own `with_truncation` explicitly), so
    clearing it here is the correct, apples-to-apples comparison for what this function actually checks — id
    agreement, not length policy — not a workaround for this one checkpoint."""
    published = HfTokenizer.from_file(hf_hub_download(model_id, "tokenizer.json", revision=revision))
    published.no_truncation()
    published.add_special_tokens(
        [
            HfAddedToken(query_marker, normalized=False, special=True),
            HfAddedToken(doc_marker, normalized=False, special=True),
        ]
    )
    for text in texts:
        for marker in (query_marker, doc_marker):
            prefixed = f"{marker} {text}"
            via_transformers = tokenizer(prefixed, add_special_tokens=True)["input_ids"]
            via_published = published.encode(prefixed).ids
            assert via_transformers == via_published, (
                f"{model_id}: tokenization of {prefixed!r} disagrees between this generator's own AutoTokenizer "
                f"({via_transformers}) and a direct replay of the published tokenizer.json ({via_published}) — "
                "candding reads the published file directly, so a disagreement here means this reference would "
                "not describe what candding actually computes"
            )


def stanford_ascii_punctuation_ids(tokenizer) -> set[int]:
    """`MultiVectorMask.resolve_with_tokenizer` transcribed by hand (`.superpowers/sdd/phase-4-facts.md`
    §1.2/§2.2): each of Python's 32 `string.punctuation` characters resolved through the tokenizer's own
    vocabulary via `convert_tokens_to_ids`, collected into a flat id set — never through a reconstructed
    multi-piece word, matching the reference's own per-token check exactly. A character that resolves to
    `unk_token_id` is not a real single-token match in this vocabulary and is left out, the same guard the
    reference's own `resolve_with_tokenizer` applies (with a warning there; every character resolves to a real
    token in both checkpoints' shared BERT-uncased vocabulary, so this path is not expected to trigger)."""
    ids: set[int] = set()
    for ch in string.punctuation:
        token_id = tokenizer.convert_tokens_to_ids(ch)
        if token_id is not None and token_id != tokenizer.unk_token_id:
            ids.add(token_id)
    return ids


def encode_stanford_query(
    encoder: torch.nn.Module,
    linear: torch.nn.Linear,
    tokenizer,
    mask_token_id: int,
    texts: list[str],
    query_marker: str,
    query_length: int,
    attend_to_mask_tokens: bool = False,
) -> list[np.ndarray]:
    """One `(query_length, dim)` array per text, every row real: `Transformer.preprocess`'s own query-expansion
    branch transcribed by hand (`.superpowers/sdd/phase-4-facts.md` §1.2) — tokenize with `padding="max_length"`
    at exactly `query_length` (the reference's own `strategy="fixed"`), then swap the ordinary `[PAD]`-filled
    tail for `mask_token_id` at exactly the positions `attention_mask` marks as padding (functionally identical
    to filling with `[MASK]` directly at encode time, since only the final `input_ids`/`attention_mask` values
    reach the encoder either way). Every position of the output, fill positions included, is kept regardless: with
    `strategy="fixed"` the reference's own scoring mask is `attention_mask OR expansion_positions`, and since the
    width already equals the floor, that union covers the whole row unconditionally.

    `attend_to_mask_tokens` (`artifact.metadata`'s own key, `.superpowers/sdd/phase-4-facts.md` §1.2 vs §3.2)
    decides what the *encoder's own self-attention* sees, not what this function returns: `False` (both
    `colbert-ir/colbertv2.0` and `answerdotai/answerai-colbert-small-v1`) leaves `attention_mask` exactly as the
    tokenizer built it, so real tokens still cannot see the `[MASK]`-filled tail; `True` (`jinaai/jina-colbert-v2`)
    replaces it with an all-ones mask of the same shape before the forward pass, so every position — fill
    positions included — is attendable to every other position."""
    rows: list[np.ndarray] = []
    for text in texts:
        encoding = tokenizer(
            f"{query_marker} {text}", truncation=True, max_length=query_length, padding="max_length"
        )
        ids = [
            mask_token_id if mask == 0 else token_id
            for token_id, mask in zip(encoding["input_ids"], encoding["attention_mask"])
        ]
        input_ids = torch.tensor([ids], dtype=torch.long)
        if attend_to_mask_tokens:
            attention_mask = torch.ones((1, len(ids)), dtype=torch.long)
        else:
            attention_mask = torch.tensor([encoding["attention_mask"]], dtype=torch.long)
        with torch.inference_mode():
            hidden = encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            vecs = linear(hidden)
            vecs = torch.nn.functional.normalize(vecs, p=2, dim=-1)
        rows.append(vecs.squeeze(0).to(torch.float32).numpy())
    return rows


def encode_stanford_document(
    encoder: torch.nn.Module,
    linear: torch.nn.Linear,
    tokenizer,
    texts: list[str],
    doc_marker: str,
    doc_maxlen: int,
    skiplist_ids: set[int],
) -> list[np.ndarray]:
    """One `(rows, dim)` array per text: every position projected and normalized first (the classification row
    included — the opposite of `encode_multi_vector_m3`'s own `hidden[:, 1:, :]`), then a **masked gather**, not
    a truncation, drops the punctuation positions (`.superpowers/sdd/phase-4-facts.md`: "the surviving rows are
    not a prefix of the original") — `MultiVectorMask.forward`'s own boolean-mask-then-select shape, transcribed
    as a list comprehension over positions here since there is no padding to exclude at batch size 1 (the same
    shape `encode_multi_vector_m3`/`encode_sparse_m3` already take)."""
    rows: list[np.ndarray] = []
    for text in texts:
        ids = tokenizer(f"{doc_marker} {text}", truncation=True, max_length=doc_maxlen)["input_ids"]
        input_ids = torch.tensor([ids], dtype=torch.long)
        with torch.inference_mode():
            hidden = encoder(input_ids=input_ids).last_hidden_state
            vecs = linear(hidden)
            vecs = torch.nn.functional.normalize(vecs, p=2, dim=-1)
        vecs = vecs.squeeze(0)
        keep = [position for position, token_id in enumerate(ids) if token_id not in skiplist_ids]
        rows.append(vecs[keep].to(torch.float32).numpy())
    return rows


def colbert_score_sum(q_reps: np.ndarray, p_reps: np.ndarray) -> float:
    """`sentence-transformers`' own `maxsim` (`util/similarity.py`, transcribed by hand, `.superpowers/sdd/
    phase-4-facts.md` §1.4): MaxSim, the plain sum, never divided by the query's own row count — `colbert_score`
    above is `BAAI/bge-m3`'s own `meanmaxsim`-shaped convention instead.

    An empty document (`p_reps.shape[0] == 0`) scores `_EMPTY_DOCUMENT_SCORE`, the identical sentinel
    `colbert_score` returns and for the identical reason: this is the actual reference this function transcribes,
    not an approximation of it. An empty query needs no matching guard here, unlike `colbert_score`: with no
    division in this formula, `token_scores.max(axis=-1).sum()` is already `0.0` for a zero-row query by numpy's
    own sum-of-empty-array identity, the same answer `candding::multi_vector::late_interaction_score` defines for
    it."""
    if p_reps.shape[0] == 0:
        return _EMPTY_DOCUMENT_SCORE
    token_scores = q_reps @ p_reps.T
    return float(token_scores.max(axis=-1).sum())


def run_stanford_colbert(desc: dict, items: list[dict], args: argparse.Namespace) -> None:
    """The `--head stanford_colbert` branch: `colbert-ir/colbertv2.0` and `answerdotai/answerai-colbert-small-v1`
    both run a bare `AutoModel` (`model_type: "bert"`) plus `load_stanford_linear`'s hand-applied, bias-free
    `torch.nn.Linear` read from the checkpoint's own root `linear.weight` — no second file, unlike `BAAI/bge-m3`'s
    `colbert_linear.pt`. `artifact.metadata` supplies the query/document markers, `query_maxlen`, `doc_maxlen`
    and `mask_punctuation`, fetched directly here rather than threaded through the command line, the same shape
    `run_multi_vector`'s own `m3_colbert` branch fetches `colbert_linear.pt` directly. `raw` and `passage` are the
    identical document-side computation (there is no marker-free "raw" variant once a marker is mandatory — see
    this file's own module doc on `run_multi_vector`'s `rows_by_column` for the same choice bge-m3 made for a
    different structural reason); `query` is a genuinely separate, fixed-length computation.

    Also the `--head jina_colbert` branch: `jinaai/jina-colbert-v2` shares this exact reference shape
    (`architectures: ["HF_ColBERT"]`, a bare `AutoModel` plus a hand-applied bias-free root `linear.weight`) with
    `colbert-ir/colbertv2.0`/`answerdotai/answerai-colbert-small-v1`, differing only in numbers this function
    already reads from `artifact.metadata` rather than hardcodes, plus two things genuinely new to this
    checkpoint: its own backbone is remote code (`auto_map` points at `jinaai/xlm-roberta-flash-implementation`),
    so `AutoModel.from_pretrained` below is threaded with `trust_remote_code`/`code_revision` the same way
    `run_sparse`'s own `mini_coil` branch already threads them for a bare `AutoModel` load — a no-op for both
    `StanfordColbert` checkpoints, whose own `args.trust_remote_code` is `False` and `args.code_revision` is
    `None`; and `attend_to_mask_tokens`, read from this checkpoint's own `artifact.metadata` below and threaded
    into `encode_stanford_query` alone, since the query side is the only place that convention changes anything
    (`.superpowers/sdd/phase-4-facts.md` §3.2)."""
    texts = [item["text"] for item in items]
    model_kwargs: dict[str, object] = {"dtype": DTYPES[args.dtype]}
    if args.code_revision is not None:
        model_kwargs["code_revision"] = args.code_revision
    encoder = AutoModel.from_pretrained(
        desc["id"],
        revision=args.revision,
        trust_remote_code=args.trust_remote_code,
        **model_kwargs,
    )
    encoder.eval()
    assert_bare_architecture(desc["id"], encoder, args.architecture)
    assert_bare_dtype(desc["id"], encoder, DTYPES[args.dtype])
    tokenizer = AutoTokenizer.from_pretrained(desc["id"], revision=args.revision, use_fast=True)

    metadata_path = Path(hf_hub_download(desc["id"], "artifact.metadata", revision=args.revision))
    metadata = json.loads(metadata_path.read_text())
    query_marker = metadata.get("query_token_id") or "[unused0]"
    doc_marker = metadata.get("doc_token_id") or "[unused1]"
    query_maxlen = metadata.get("query_maxlen") or 32
    doc_maxlen = metadata.get("doc_maxlen") or desc["default_max_length"]
    mask_punctuation = metadata.get("mask_punctuation", True)
    attend_to_mask_tokens = metadata.get("attend_to_mask_tokens", False)
    print(
        f"{desc['id']}: query_marker={query_marker!r} doc_marker={doc_marker!r} query_maxlen={query_maxlen} "
        f"doc_maxlen={doc_maxlen} mask_punctuation={mask_punctuation} attend_to_mask_tokens={attend_to_mask_tokens}"
    )

    register_stanford_markers(tokenizer, query_marker, doc_marker)
    assert_transformers_tokenizer_matches_the_published_file(
        desc["id"], tokenizer, query_marker, doc_marker, texts, args.revision
    )
    mask_token_id = tokenizer.mask_token_id
    assert mask_token_id is not None, f"{desc['id']}: tokenizer has no mask_token_id"

    linear, dim, hidden_size = load_stanford_linear(desc["id"], DTYPES[args.dtype], args.revision)
    assert hidden_size == int(encoder.config.hidden_size), (
        f"{desc['id']}: linear.weight in_features {hidden_size} != config.hidden_size "
        f"{encoder.config.hidden_size}"
    )

    skiplist_ids = stanford_ascii_punctuation_ids(tokenizer) if mask_punctuation else set()

    document_rows = encode_stanford_document(
        encoder, linear, tokenizer, texts, doc_marker, doc_maxlen, skiplist_ids
    )
    query_rows = encode_stanford_query(
        encoder, linear, tokenizer, mask_token_id, texts, query_marker, query_maxlen, attend_to_mask_tokens
    )

    long_text = next(item["text"] for item in items if item["name"] == "long")
    empty_tokens = len(tokenizer("", truncation=True, max_length=doc_maxlen)["input_ids"])
    long_tokens = len(tokenizer(long_text, truncation=True, max_length=doc_maxlen)["input_ids"])

    rows_by_column = {"raw": document_rows, "query": query_rows, "passage": document_rows}
    matrices = {name: to_row_major(column_rows) for name, column_rows in rows_by_column.items()}
    tensors = {f"{name}_{key}": array for name, matrix in matrices.items() for key, array in matrix.items()}

    scores = np.zeros((len(items), len(items)), dtype=np.float32)
    for i, query_reps in enumerate(query_rows):
        for j, document_reps in enumerate(document_rows):
            scores[i, j] = colbert_score_sum(query_reps, document_reps)
    tensors["scores"] = scores

    commit = HfApi().model_info(desc["id"], revision=args.revision).sha
    out = FIXTURES / desc["id"].replace("/", "__")
    out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out / "multi_vector.safetensors"))
    meta = {
        "model_id": desc["id"],
        "revision": args.revision or "main",
        "commit": commit,
        "code_revision": args.code_revision,
        "head": args.head,
        "dim": dim,
        "max_length": doc_maxlen,
        "n_inputs": len(texts),
        "dtype": args.dtype,
        "device": args.device,
        "head_dtype": args.dtype,
        "keeps_cls_row": True,
        "projection_in": hidden_size,
        "projection_out": dim,
        "projection_bias": False,
        "normalize": True,
        "score_reduction": "sum",
        "attend_to_mask_tokens": attend_to_mask_tokens,
        "empty_tokens": empty_tokens,
        "long_tokens": long_tokens,
        "generated": dt.date.today().isoformat(),
        "versions": {k: md.version(k) for k in ("sentence-transformers", "transformers", "torch", "safetensors")},
    }
    meta_path = out / "multi_vector_meta.json"
    if meta_path.exists():
        previous = json.loads(meta_path.read_text()).get("expected_row_count_divergence")
        if previous:
            meta["expected_row_count_divergence"] = previous
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"wrote {out} head={args.head} dim={dim} dtype={args.dtype} device={args.device} "
        f"rows_raw={len(tensors['raw_values'])} rows_query={len(tensors['query_values'])}"
    )


def apply_rerank_activation(raw: float, activation: str) -> float:
    """The identical two-variant formula `crate::rerank::ScoreActivation::apply` implements on the Rust side —
    reproduced here independently, in plain Python, rather than deferred to a checkpoint's own convenience method
    (`jinaai/jina-reranker-v1-tiny-en`'s own `compute_score` sigmoids internally; `cross-encoder/
    ms-marco-MiniLM-L6-v2` has no such method at all), so the *same* two-line arithmetic is what both `ms-marco`
    (identity) and `jina-reranker-v1-tiny-en` (sigmoid, live-verified against that checkpoint's own `compute_score`
    to exactly reproduce it — see `registry::rerank::JINA_RERANKER_V1_TINY_EN`'s own doc) take, independent of
    which head-specific wrapper a checkpoint happens to publish."""
    if activation == "identity":
        return raw
    if activation == "sigmoid":
        return 1.0 / (1.0 + math.exp(-raw))
    raise AssertionError(f"unknown score_activation {activation!r}")


def encode_pair_longest_first(backend, max_length: int, query: str, document: str):
    """`tokenizers`' own default pair-truncation strategy: alternately remove one token from whichever side is
    currently longer. `cross-encoder/ms-marco-MiniLM-L6-v2` and `jinaai/jina-reranker-v1-tiny-en`'s own measured
    policy (`registry::rerank::PairTruncationPolicy::LongestFirst`, `.superpowers/sdd/phase-5-facts.md` §1.3)."""
    backend.enable_truncation(max_length=max_length)
    return backend.encode(query, document)


def encode_pair_preserve_query(backend, max_length: int, query: str, document: str):
    """`FlagEmbedding`'s own three-stage algorithm
    (`scripts/.venv/lib/python3.13/site-packages/FlagEmbedding/inference/reranker/encoder_only/base.py::
    BaseReranker.compute_score_single_gpu`, read in full this part), reproduced stage by stage with the identical
    primitives `candding`'s own Rust `tokenizer::pair::encode_pair_preserving_query` uses — the Python
    `tokenizers` package is a binding of the same underlying Rust crate, so `Encoding.truncate`/
    `Tokenizer.num_special_tokens_to_add`/`Tokenizer.post_process` are the same operations, not an approximation
    of them: (1) the query alone, truncated to three quarters of `max_length`
    (`query_max_length = max_length * 3 // 4`, `BaseReranker.__init__`'s own default when neither the caller nor
    the instance overrides it — `if query_max_length is None: query_max_length = max_length * 3 // 4`); (2) the
    document alone, left untruncated at this stage rather than pre-capped to `max_length` the way FlagEmbedding's
    own code does — provably equivalent, since both bound the *final* merge to the identical `max_length` and the
    merge alone already computes exactly how much the document must give up regardless of how long it started;
    (3) the two combined, with a final trim that can only ever shrink the document further (FlagEmbedding's own
    `truncation='only_second'`), then special tokens added. `registry::rerank::PairTruncationPolicy::
    PreserveQueryToThreeQuarters`'s own doc has the same citation; `tests/support/rerank`'s own
    `assert_registry_matches` fails a fixture whose `input` disagrees with the registry entry that names this
    policy."""
    backend.no_truncation()
    query_budget = (max_length * 3) // 4
    query_encoding = backend.encode(query, None, add_special_tokens=False)
    query_encoding.truncate(query_budget, stride=0, direction="right")
    document_encoding = backend.encode(document, None, add_special_tokens=False)
    added_tokens = backend.num_special_tokens_to_add(True)
    effective_max_length = max(max_length - added_tokens, 0)
    total = len(query_encoding.ids) + len(document_encoding.ids)
    if total > effective_max_length:
        keep = max(effective_max_length - len(query_encoding.ids), 0)
        document_encoding.truncate(keep, stride=0, direction="right")
    return backend.post_process(query_encoding, document_encoding, add_special_tokens=True)


PAIR_ENCODERS = {
    "longest_first": encode_pair_longest_first,
    "preserve_query_to_three_quarters": encode_pair_preserve_query,
}


def pair_truncation_of(desc: dict) -> str:
    """The truncation policy of a descriptor whose `input` is a segment pair, `{"kind": "pair", "truncation": ...}`,
    the shape `registry::rerank::RerankInput` serializes to; any other input kind is refused, since `PAIR_ENCODERS`
    is the only way this function's callers build a pair."""
    rerank_input = desc["input"]
    if rerank_input["kind"] != "pair":
        raise AssertionError(f"{desc['id']}: input kind {rerank_input['kind']!r} is not a segment pair")
    return rerank_input["truncation"]


def model_card_prompt_affixes(readme: str) -> tuple[str, str]:
    """The `prefix` and `suffix` string literals a prompt reranker's model card glues around each content line, read
    with `ast` from the one python block under `### Using Transformers` in the snapshot's own `README.md`, so no
    character of them is retyped here."""
    section = readme.split("### Using Transformers", 1)[1].split("### vLLM Usage", 1)[0]
    (block,) = re.findall(r"```python\n(.*?)```", section, flags=re.S)
    literals: dict[str, str] = {}
    for node in ast.walk(ast.parse(block)):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("prefix", "suffix") and isinstance(node.value, ast.Constant):
                literals[node.targets[0].id] = node.value.value
    return literals["prefix"], literals["suffix"]


def default_rerank_instruction(snapshot: Path) -> str:
    """The instruction a prompt reranker renders when the caller gives none: `config_sentence_transformers.json`'s
    prompt under its `default_prompt_name`."""
    config = json.loads((snapshot / "config_sentence_transformers.json").read_text())
    return config["prompts"][config["default_prompt_name"]]


def render_rerank_prompt(tokenizer, instruction: str, query: str, document: str) -> str:
    """The checkpoint's own chat template rendered with sentence-transformers' message roles: the instruction as the
    `system` message, then `query` and `document`. The system message is always present, so an empty instruction
    renders empty rather than falling back to the template's default."""
    messages = [
        {"role": "system", "content": instruction},
        {"role": "query", "content": query},
        {"role": "document", "content": document},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False)


def restore_prompt_suffix(ids: list[int], max_length: int, suffix_ids: list[int]) -> list[int]:
    """sentence-transformers' own cut of a rendered prompt: right truncation at `max_length`, then
    `Transformer._restore_chat_template_suffix` writing the template's suffix back over the tail of a row that
    reached `max_length`."""
    if len(ids) < max_length:
        return list(ids)
    kept = list(ids[:max_length])
    keep = min(len(suffix_ids), len(kept))
    kept[len(kept) - keep :] = suffix_ids[len(suffix_ids) - keep :]
    return kept


def rerank_head(desc: dict, args: argparse.Namespace) -> dict:
    """The head in `registry::rerank::RerankHead`'s serialized shape, `{"kind": ...}`: the descriptor's head, whose
    `kind` must be the `--head` the recipe passed."""
    head = desc["head"]
    if head["kind"] != args.head:
        raise AssertionError(f"{desc['id']}: --head {args.head!r} is not the descriptor's head {head!r}")
    return head


def encode_rerank_scores(
    model: torch.nn.Module,
    backend,
    queries: list[str],
    documents: list[str],
    max_length: int,
    activation: str,
    pair_truncation: str,
    device: str = "cpu",
) -> tuple[np.ndarray, list[list[int]]]:
    """The full `len(queries) x len(documents)` score matrix, one real forward pass per pair — no case excluded,
    the house rule this milestone's own brief names by name after an earlier milestone silently dropped 17 of 81
    checked pairs. Also returns every `[i, j]` pair whose combined, untruncated length exceeds `max_length`, by
    comparing against a second, untruncated encode of the identical pair — not derived from counting words.

    `backend` must be a `tokenizers.Tokenizer` loaded directly from the published `tokenizer.json`
    (`Tokenizer.from_file`), **not** `AutoTokenizer.from_pretrained(...).backend_tokenizer` — a real, measured
    divergence found this part, distinct from the `__call__` bug below. For `BAAI/bge-reranker-base`,
    `AutoTokenizer`'s own construction of the fast tokenizer drops a `Replace(" {2,}" -> " ")` normalizer step
    the published file declares and adds a `WhitespaceSplit` pre-tokenizer step the file does not — both
    silently, both confirmed by comparing `auto_tokenizer.backend_tokenizer.normalizer`/`.pre_tokenizer` against
    a fresh `Tokenizer.from_file(tokenizer.json)`'s own
    (`.superpowers/sdd/evidence/phase-5-scratchpad/p5c/32-investigate-whitespace-divergence.txt`). The net effect: the `whitespace` fixture item (`"   \\n\\t  "`) tokenizes to
    zero ids through `AutoTokenizer`'s rebuilt pipeline and one real id (`6`) through the published file — the
    same *class* of defect `golden-vector-testing`'s own skill doc already names for the dense path (`bge-m3`'s
    `whitespace` fixture disagreeing between `AutoTokenizer` and the raw file), encountered here for the first
    time on the rerank path because Part 2's own two checkpoints (`Family::Bert`/plain BPE) never happened to
    trigger it. Caught because `scores_match_the_reference_for_every_pair` failed loudly at pair `[0, 4]`
    (`short`/`whitespace`) rather than silently comparing the wrong tokenization — the milestone's own trap, this
    time in the generator's tokenizer choice rather than in the checkpoint's activation.

    Goes through the raw backend rather than `PreTrainedTokenizerBase.__call__`, because `__call__` has a second,
    independent, real, measured bug for exactly the case this milestone's own brief asks about by name:
    `tokenizer(query, "", truncation=True, max_length=512)` for
    `cross-encoder/ms-marco-MiniLM-L6-v2` silently treats the empty-string *document* as Python-falsy and
    collapses to a **single-sequence** encoding — `[CLS] query [SEP]`, 12 tokens, `token_type_ids` all zero, no
    second segment at all — where `tokenizer(query, " ")` (a non-empty whitespace document, content-wise
    equivalent once normalized) and the identical call through the raw backend both produce a real **pair**,
    `[CLS] query [SEP] [SEP]`, 13 tokens, a genuine `1` at the trailing position
    (`.superpowers/sdd/evidence/phase-5-scratchpad/p5b/13-check-empty-pair.txt`, measured directly against the
    real tokenizer). This is a
    `transformers`-library wrapper artifact, not a fact about the published `tokenizer.json` or the checkpoint's
    own weights: the raw backend's own `.encode(query, "")` already returns the real 13-token pair, confirming the
    collapse happens in `__call__`'s own Python-level argument handling, not inside the `tokenizers` crate both
    this reference and candding's own Rust `encode_pairs` actually replay. candding always builds a real pair
    (`tokenizers::Tokenizer::encode((query, document), true)`, a `Dual` `EncodeInput` regardless of either side's
    content), so a reference generated through `__call__` would silently score the wrong input for every pair
    with an empty side — not merely disagree by floating-point noise, but by construction, on a differently
    shaped input; found by exactly the '17 of 81' check this house rule protects against.

    `pair_truncation` selects which of `PAIR_ENCODERS` above assembles the real, truncated pair — the checkpoint's
    own measured `registry::rerank::PairTruncationPolicy`, read fresh on every call rather than fixed once, the
    same discipline `candding`'s own `TextTokenizer::encode_pairs` follows. Both encoders build on the identical
    raw-backend primitives, so the empty-pair fix above applies to either one, not only to `longest_first`.

    `device` is where the input tensors go and must be where `model` already lives: `cpu` for the float32 matrix,
    `cpu` or `mps` for `measure_rerank_half_precision`'s runs of the same path."""
    encode_pair = PAIR_ENCODERS[pair_truncation]
    scores = np.zeros((len(queries), len(documents)), dtype=np.float32)
    truncated_pairs: list[list[int]] = []
    for i, query in enumerate(queries):
        for j, document in enumerate(documents):
            backend.no_truncation()
            untruncated_len = len(backend.encode(query, document).ids)
            encoding = encode_pair(backend, max_length, query, document)
            if untruncated_len > len(encoding.ids):
                truncated_pairs.append([i, j])
            input_ids = torch.tensor([encoding.ids], device=device)
            attention_mask = torch.tensor([encoding.attention_mask], device=device)
            token_type_ids = torch.tensor([encoding.type_ids], device=device)
            with torch.no_grad():
                out = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                )
            raw = out.logits.view(-1)[0].item()
            scores[i, j] = apply_rerank_activation(raw, activation)
    return scores, truncated_pairs


def load_rerank_model(desc: dict, args: argparse.Namespace, dtype: torch.dtype, **placement: object) -> torch.nn.Module:
    """The one bare load every `plain` and `disk_offload` rerank run goes through, the float32 matrix and each
    half-precision measurement alike, so the class, module and dtype guards hold for all of them:
    `AutoModelForCausalLM` for a prompt input, whose head reads the language model's own logits, and
    `AutoModelForSequenceClassification` for a pair or a windowed pair. `placement` is the disk-offload route's
    accelerate arguments, or a windowed run's `code_revision`, empty for any other plain load; every parameter is
    checked, since an offloaded one keeps the dtype on the meta device."""
    model_kwargs: dict[str, object] = {"dtype": dtype, **placement}
    if desc.get("num_labels") is not None:
        model_kwargs["num_labels"] = desc["num_labels"]
    auto = AutoModelForCausalLM if desc["input"]["kind"] == "prompt" else AutoModelForSequenceClassification
    model = auto.from_pretrained(
        desc["id"], revision=args.revision, trust_remote_code=args.trust_remote_code, **model_kwargs
    )
    model.eval()
    assert_bare_architecture(desc["id"], model, args.architecture, remote=args.trust_remote_code)
    assert_bare_dtype(desc["id"], model, dtype)
    dtypes = {str(parameter.dtype) for parameter in model.parameters()}
    assert dtypes == {str(dtype)}, f"{desc['id']}: parameters in {sorted(dtypes)}, expected {dtype}"
    return model


RERANK_HALF_DEVICES = ("cpu", "mps")


def half_precision_absences(desc: dict) -> dict[str, dict[str, str]]:
    """Which devices each half dtype is not measured on, with the reason `rerank_meta.json` records: the descriptor's
    own `half_precision_absent` (`{dtype: {device: reason}}`, for a device the reference cannot run on at this size),
    and MPS when torch has none. The rerank golden suite refuses a `null` figure without its reason."""
    declared = desc.get("half_precision_absent", {})
    unknown = set(declared) - set(RERANK_HALF_DTYPES)
    assert not unknown, f"{desc['id']}: half_precision_absent names {sorted(unknown)}, not a half dtype"
    absences: dict[str, dict[str, str]] = {}
    for name in RERANK_HALF_DTYPES:
        absent = dict(declared.get(name, {}))
        assert set(absent) <= set(RERANK_HALF_DEVICES), f"{desc['id']}: {name} absent on {sorted(absent)}"
        assert all(reason.strip() for reason in absent.values()), f"{desc['id']}: {name} absent without a reason"
        if not torch.backends.mps.is_available():
            absent.setdefault("mps", "torch had no MPS on the generating machine")
        assert set(absent) != set(RERANK_HALF_DEVICES), f"{desc['id']}: {name} would be measured on no device"
        absences[name] = absent
    return absences


def measure_rerank_half_precision(desc: dict, reference: np.ndarray, score_at) -> dict[str, dict[str, object]]:
    """The reference's own half-precision deviation: `score_at(dtype, device)` runs the same pairs through the same
    path as the float32 matrix `reference`, at each of `RERANK_HALF_DTYPES`, on the CPU and on MPS, and each run is
    recorded as its max absolute difference from `reference`. The rerank golden suite derives every F16 and BF16
    ceiling from these figures, so they are measured here, beside the matrix they are measured against, rather than
    typed into the tests. A device `half_precision_absences` names is not run: its figure is `None` and its reason
    goes under `absent`; a dtype and device pair torch cannot run otherwise raises instead of being skipped."""
    measured: dict[str, dict[str, object]] = {}
    for name, absent in half_precision_absences(desc).items():
        figures: dict[str, object] = {"cpu": None, "mps": None}
        for device in RERANK_HALF_DEVICES:
            if device in absent:
                print(f"{desc['id']}: {name} on {device} not measured: {absent[device]}", flush=True)
                continue
            scores = score_at(RERANK_HALF_DTYPES[name], device)
            if device == "mps":
                torch.mps.empty_cache()
            assert np.isfinite(scores).all(), f"{desc['id']}: {name} on {device} produced a non-finite score"
            worst = float(np.abs(scores.astype(np.float64) - reference.astype(np.float64)).max())
            figures[device] = worst
            print(f"{desc['id']}: {name} on {device} max abs {worst!r} from the float32 matrix", flush=True)
        if absent:
            figures["absent"] = absent
        measured[name] = figures
    return measured


def placed_model(desc: dict, args: argparse.Namespace, dtype: torch.dtype, device: str) -> torch.nn.Module:
    model = load_rerank_model(desc, args, dtype).to(device)
    placed = next(model.parameters()).device.type
    assert placed == device, f"{desc['id']}: {dtype} parameters on {placed}, expected {device}"
    return model


def score_pair_reranker(desc: dict, args: argparse.Namespace, texts: list[str]) -> dict:
    """A segment-pair reranker's matrix, half-precision figures and fed ids. The tokenizer is the published
    `tokenizer.json` read directly, never `AutoTokenizer.from_pretrained(...)`: `encode_rerank_scores`'s own doc
    has the divergence Phase 5a found for `BAAI/bge-reranker-base`, where `AutoTokenizer` drops a `Replace`
    normalizer step and adds a `WhitespaceSplit` pre-tokenizer step the file does not declare. The ids come from
    the same policy-aware encoder as the scores, so each count is what its score was computed against. A pair
    reranker's reference always loads plainly; `reference_route` refuses any other route for it before a load."""
    route = reference_route(desc)
    max_length = desc["default_max_length"]
    activation = desc["score_activation"]
    pair_truncation = pair_truncation_of(desc)
    backend = HfTokenizer.from_file(hf_hub_download(desc["id"], "tokenizer.json", revision=args.revision))

    def score_at(dtype: torch.dtype, device: str) -> tuple[np.ndarray, list[list[int]]]:
        model = placed_model(desc, args, dtype, device)
        result = encode_rerank_scores(
            model, backend, texts, texts, max_length, activation, pair_truncation, device=device
        )
        del model
        return result

    scores, truncated_pairs = score_at(DTYPES[args.dtype], "cpu")

    def half_score_at(dtype: torch.dtype, device: str) -> np.ndarray:
        half, pairs = score_at(dtype, device)
        assert pairs == truncated_pairs, f"{desc['id']}: {dtype} on {device} truncated other pairs than float32"
        return half

    encode_pair = PAIR_ENCODERS[pair_truncation]
    return {
        "scores": scores,
        "truncated_pairs": truncated_pairs,
        "half_precision_max_abs": measure_rerank_half_precision(desc, scores, half_score_at),
        "ids": [[encode_pair(backend, max_length, q, d).ids for d in texts] for q in texts],
        "head": rerank_head(desc, args),
        "input": desc["input"],
        "reference_route": route,
    }


def assert_auto_tokenizer_matches_the_published_file(
    model_id: str, auto, backend, texts: list[str]
) -> None:
    """The checkpoint's own `rerank` tokenizes with a transformers `AutoTokenizer`, and candding with the published
    `tokenizer.json`; the windows each cuts are the same only if both give the same ids. Checked for every fixture
    text as bare content and with the special tokens, before anything is scored."""
    for index, text in enumerate(texts):
        for special in (False, True):
            ours = backend.encode(text, add_special_tokens=special).ids
            theirs = auto(text, add_special_tokens=special)["input_ids"]
            assert ours == theirs, f"{model_id}: text {index} (special tokens {special}) tokenizes differently"


def windowed_pairs(model: torch.nn.Module, auto, texts: list[str], max_length: int, query_cap: int, overlap: int):
    """Every (query, document) pair's windows, each window's full ids, cut by the loaded module's own
    `reranker_tokenize_preproc`, the function its `rerank` calls, with the same tokenizer and parameters."""
    preproc = sys.modules[type(model).__module__].reranker_tokenize_preproc
    windows = []
    for query in texts:
        row = []
        for document in texts:
            merged, pids = preproc(
                query, [document], tokenizer=auto, max_length=max_length, max_query_length=query_cap,
                overlap_tokens=overlap,
            )
            assert pids == [0] * len(merged) and merged, pids
            row.append([window["input_ids"] for window in merged])
        windows.append(row)
    return windows


def score_windowed_reranker(desc: dict, args: argparse.Namespace, texts: list[str]) -> dict:
    """A windowed reranker's matrix, half-precision figures and fed ids, every score from the checkpoint's own
    `rerank`, one (query, document) pair per call, with the maximum length, query cap and overlap the descriptor's
    input names. `rerank` cuts the document with its module's `reranker_tokenize_preproc`, scores every window in one
    padded batch, takes the sigmoid of each upcast logit and reports the largest, so the descriptor's activation must
    be `sigmoid`. The windows recorded are that function's output for the same pair and parameters: each pair's
    window lengths under `window_tokens`, their concatenated ids as the pair's `ids`, and the `long` text against
    itself, whose query is capped and whose document takes three windows, as `windowed_pair`.

    The model loads through `load_rerank_model` with the descriptor's `code_revision` and the dtype passed
    explicitly, since the repository's own loader otherwise loads bfloat16 (`.superpowers/sdd/phase-5c-facts.md` §0).
    `rerank` builds its tokenizer from `name_or_path` at the default branch when the model carries none; the run
    hands it the `AutoTokenizer` at the pinned revision instead, after checking that tokenizer against the published
    `tokenizer.json`. A pair is recorded under `truncated_pairs` when the model is not fed the untruncated pair: when
    the document takes more than one window or the query is capped."""
    route = reference_route(desc)
    if desc["score_activation"] != "sigmoid":
        raise AssertionError(f"{desc['id']}: rerank reports a sigmoid, the descriptor says {desc['score_activation']}")
    windowed = desc["input"]
    max_length, query_cap, overlap = desc["default_max_length"], windowed["query_cap"], windowed["overlap"]
    backend = HfTokenizer.from_file(hf_hub_download(desc["id"], "tokenizer.json", revision=args.revision))
    auto = AutoTokenizer.from_pretrained(desc["id"], revision=args.revision)
    assert_auto_tokenizer_matches_the_published_file(desc["id"], auto, backend, texts)
    windows: list = []

    def score_at(dtype: torch.dtype, device: str) -> np.ndarray:
        model = load_rerank_model(desc, args, dtype, code_revision=args.code_revision).to(device)
        placed = next(model.parameters()).device.type
        assert placed == device, f"{desc['id']}: {dtype} parameters on {placed}, expected {device}"
        model._tokenizer = auto
        if not windows:
            windows.extend(windowed_pairs(model, auto, texts, max_length, query_cap, overlap))
        scores = np.zeros((len(texts), len(texts)), dtype=np.float32)
        started = time.time()
        for i, query in enumerate(texts):
            for j, document in enumerate(texts):
                (result,) = model.rerank(
                    query, [document], max_length=max_length, max_query_length=query_cap, overlap_tokens=overlap
                )
                assert result["index"] == 0, result
                scores[i, j] = result["relevance_score"]
            print(f"{desc['id']} {dtype} on {device}: query {i + 1} of {len(texts)} at {time.time() - started:.0f}s", flush=True)
        del model
        return scores

    scores = score_at(DTYPES[args.dtype], "cpu")
    long = next(i for i, text in enumerate(texts) if len(backend.encode(text, add_special_tokens=False).ids) > max_length)
    truncated_pairs = []
    for i, query in enumerate(texts):
        for j, document in enumerate(texts):
            untruncated = backend.encode(query, document).ids
            if windows[i][j] != [untruncated]:
                truncated_pairs.append([i, j])
    return {
        "scores": scores,
        "truncated_pairs": truncated_pairs,
        "half_precision_max_abs": measure_rerank_half_precision(desc, scores, score_at),
        "ids": [[[token for window in pair for token in window] for pair in row] for row in windows],
        "window_tokens": [[[len(window) for window in pair] for pair in row] for row in windows],
        "windowed_pair": {"query": long, "document": long, "windows": windows[long][long]},
        "head": rerank_head(desc, args),
        "input": desc["input"],
        "reference_route": route,
    }


def prompt_rerank_scores(
    model: torch.nn.Module, ids: list[list[list[int]]], head: dict, activation: str, device: str, label: str
) -> np.ndarray:
    """One bare causal-LM forward per prompt, batch one and `logits_to_keep=1`: the true token's logit minus the
    false token's at the last position, subtracted in the model dtype and then upcast, `LogitScore`'s own order,
    which equals the checkpoint's `CrossEncoder` score bitwise at batch one (`.superpowers/sdd/phase-5b-facts.md`
    §2, §9). `device` is where the input ids go: the device the model runs on, which for a disk-offloaded model is
    accelerate's execution device. Prints one line per query, so a long run shows progress."""
    scores = np.zeros((len(ids), len(ids[0])), dtype=np.float32)
    started = time.time()
    with torch.no_grad():
        for i, row in enumerate(ids):
            for j, prompt in enumerate(row):
                logits = model(input_ids=torch.tensor([prompt], device=device), logits_to_keep=1).logits[0, -1]
                raw = (logits[head["true_token_id"]] - logits[head["false_token_id"]]).float().item()
                scores[i, j] = apply_rerank_activation(raw, activation)
            print(f"{label}: query {i + 1} of {len(ids)} scored at {time.time() - started:.0f}s", flush=True)
    return scores


# How a prompt reranker's reference loads and runs the model, named by its descriptor's `reference_route`.
REFERENCE_ROUTES = ("plain", "disk_offload", "layerwise")


def reference_route(desc: dict) -> dict:
    """The descriptor's `reference_route`, `{"kind": "plain"}` when it names none: the plain route is the one bare
    `from_pretrained` load every reference used before a checkpoint outgrew the generating machine. Any other route
    must be named, and only a prompt reranker's reference has one."""
    return validated_route(desc, desc.get("reference_route", {"kind": "plain"}))


def validated_route(desc: dict, route: dict) -> dict:
    """`route` if it is one `prompt_route_scorer` runs for `desc`: a known kind, another than `plain` only for a prompt
    input, and for `disk_offload` an accelerate `max_memory` per device the reference runs on, each budgeting only that
    device and the CPU."""
    if route.get("kind") not in REFERENCE_ROUTES:
        raise AssertionError(f"{desc['id']}: reference_route {route!r} is not one of {REFERENCE_ROUTES}")
    if route["kind"] != "plain" and desc["input"]["kind"] != "prompt":
        raise AssertionError(f"{desc['id']}: only a prompt reranker's reference runs through {route['kind']}")
    if route["kind"] == "disk_offload":
        budgets = route["max_memory"]
        assert set(budgets) == set(RERANK_HALF_DEVICES), f"{desc['id']}: disk_offload budgets for {sorted(budgets)}"
        for device, budget in budgets.items():
            assert device in budget and set(budget) <= {device, "cpu"}, f"{desc['id']}: a {device} run budgets {budget}"
    return route


def layerwise_scores(
    desc: dict, args: argparse.Namespace, dtype: torch.dtype, device: str, ids: list[list[list[int]]], head: dict, label: str
) -> np.ndarray:
    """The layerwise route: transformers' own `Qwen3DecoderLayer`, `Qwen3RMSNorm` and `Qwen3RotaryEmbedding`, built from
    the snapshot's config and filled with the snapshot's tensors cast to `dtype`, one decoder layer resident at a time
    and run over every prompt before the next is read, so a checkpoint whose weights do not fit at `dtype` reads each
    layer once. It replays `Qwen3Model.forward` and `Qwen3ForCausalLM.forward` (transformers 5.16.1,
    `models/qwen3/modeling_qwen3.py`) for each prompt at batch one, exactly as the plain route calls them:

    - the config through `AutoConfig`, with the `sdpa` attention `from_pretrained` resolves on this machine and the
      config's own `use_cache`; every layer a `full_attention` one, the only mask this route builds;
    - `inputs_embeds`: the rows of `model.embed_tokens.weight` for the prompt's ids, cast to `dtype` (an embedding is
      a gather, so this is the module on the cast table);
    - `position_ids = arange(T)`, the causal mask from `create_causal_mask` with the model's own arguments, and the
      rotary embedding, whose buffers stay float32 at any dtype under `from_pretrained` as in a fresh module;
    - layer `i` over every prompt with a fresh `DynamicCache`: in the model's own call one cache holds only earlier
      layers' entries, and layer `i` reads and writes only its own, empty in both;
    - the final norm over the whole sequence, then the last position through the unembedding matrix, `lm_head`'s own
      `logits_to_keep=1` call: `lm_head.weight` for an untied checkpoint and the embedding table for a tied one, each
      checked against the file and `tie_word_embeddings`; the score subtracted in `dtype`, then upcast.

    On the 0.6B this is bitwise equal to the plain route on all 81 prompts at CPU float32 and MPS float16 and bfloat16
    (`.superpowers/sdd/phase-5b-facts.md` §10), which `just golden-rerank-route-check` reproduces from this file."""
    from huggingface_hub.errors import EntryNotFoundError
    from transformers import AutoConfig, DynamicCache
    from transformers.masking_utils import create_causal_mask
    from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RMSNorm, Qwen3RotaryEmbedding

    fetch = lambda name: Path(hf_hub_download(desc["id"], name, revision=args.revision))  # noqa: E731
    try:
        weight_map = json.loads(fetch("model.safetensors.index.json").read_text())["weight_map"]
        shards = sorted(set(weight_map.values()))
    except EntryNotFoundError:
        weight_map, shards = None, ["model.safetensors"]
    where = {}
    for shard in shards:
        path = fetch(shard)
        with safe_open(str(path), framework="pt") as weights:
            where.update({name: path for name in weights.keys()})
    if weight_map is not None:
        assert set(where) == set(weight_map), f"{desc['id']}: the shards do not hold the index's tensors"

    def tensor(name: str) -> torch.Tensor:
        with safe_open(str(where[name]), framework="pt") as weights:
            return weights.get_tensor(name)

    config = AutoConfig.from_pretrained(desc["id"], revision=args.revision)
    architectures = config.architectures or []
    assert architectures == [args.architecture], f"{desc['id']}: config.json names {architectures}"
    config._attn_implementation = "sdpa"
    assert set(config.layer_types) == {"full_attention"}, f"{desc['id']}: layer types {set(config.layer_types)}"
    untied = "lm_head.weight" in where
    assert untied != config.tie_word_embeddings, f"{desc['id']}: tie_word_embeddings {config.tie_word_embeddings}, lm_head.weight on disk {untied}"
    prompts = [prompt for row in ids for prompt in row]
    started = time.time()
    with torch.no_grad():
        with safe_open(str(where["model.embed_tokens.weight"]), framework="pt") as weights:
            table = weights.get_slice("model.embed_tokens.weight")
            rows = {token: table[token : token + 1][0] for token in sorted({t for p in prompts for t in p})}
        rotary = Qwen3RotaryEmbedding(config=config).to(device)
        hidden, masks, positions, rotations = [], [], [], []
        for prompt in prompts:
            embedded = torch.stack([rows[token] for token in prompt])[None].to(dtype).to(device)
            cache = DynamicCache(config=config)
            position_ids = (torch.arange(embedded.shape[1], device=embedded.device) + cache.get_seq_length()).unsqueeze(0)
            masks.append(create_causal_mask(config=config, inputs_embeds=embedded, attention_mask=None,
                                            past_key_values=cache, position_ids=position_ids))
            positions.append(position_ids)
            rotations.append(rotary(embedded, position_ids))
            hidden.append(embedded)
        del rows
        for i in range(config.num_hidden_layers):
            prefix = f"model.layers.{i}."
            with torch.device("meta"):
                layer = Qwen3DecoderLayer(config, i)
            state = {name[len(prefix) :]: tensor(name).to(dtype).to(device) for name in where if name.startswith(prefix)}
            layer.load_state_dict(state, strict=True, assign=True)
            layer.eval()
            del state
            for k in range(len(prompts)):
                hidden[k] = layer(hidden[k], attention_mask=masks[k], position_embeddings=rotations[k],
                                  position_ids=positions[k], past_key_values=DynamicCache(config=config),
                                  use_cache=config.use_cache)
            del layer
            if device == "mps":
                torch.mps.synchronize()
                torch.mps.empty_cache()
            if i % 6 == 5 or i == config.num_hidden_layers - 1:
                print(f"{label}: layer {i + 1} of {config.num_hidden_layers} at {time.time() - started:.0f}s", flush=True)
        with torch.device("meta"):
            norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        norm.load_state_dict({"weight": tensor("model.norm.weight").to(dtype).to(device)}, strict=True, assign=True)
        unembedding = tensor("lm_head.weight" if untied else "model.embed_tokens.weight").to(dtype).to(device)
        scores = np.zeros((len(ids), len(ids[0])), dtype=np.float32)
        for k in range(len(prompts)):
            logits = torch.nn.functional.linear(norm(hidden[k])[:, -1:, :], unembedding)[0, -1]
            raw = (logits[head["true_token_id"]] - logits[head["false_token_id"]]).float().item()
            scores[k // len(ids[0]), k % len(ids[0])] = apply_rerank_activation(raw, desc["score_activation"])
        del unembedding
    print(f"{label}: {len(prompts)} prompts at {time.time() - started:.0f}s", flush=True)
    return scores


def offloaded_model(desc: dict, args: argparse.Namespace, dtype: torch.dtype, device: str, route: dict, folder: str) -> torch.nn.Module:
    """The disk-offload route's load: accelerate's `device_map="auto"` under the route's `max_memory` for `device`,
    the modules past the budget offloaded to `folder` (transformers 5.16.1 reads them straight from the safetensors
    files and casts them per forward). Every module runs on `device`: a module on the CPU or on disk is moved there
    for its forward and dropped after it. On the 0.6B this route is bitwise equal to the plain load at float32,
    float16 and bfloat16 (`.superpowers/sdd/phase-5b-facts.md` §10), and `just golden-rerank-route-check`
    reproduces that comparison from this file."""
    budget = route["max_memory"][device]
    # A copy: from_pretrained rewrites the dict it is given into bytes, and the meta records the descriptor's budget.
    model = load_rerank_model(desc, args, dtype, device_map="auto", max_memory=dict(budget), offload_folder=folder)
    placement = [str(place) for place in model.hf_device_map.values()]
    assert set(placement) <= {device, "cpu", "disk"}, f"{desc['id']}: placed on {sorted(set(placement))}"
    counts = {place: placement.count(place) for place in sorted(set(placement))}
    print(f"{desc['id']}: disk_offload {dtype} on {device} under {budget}: modules {counts}", flush=True)
    if route.get("require_disk"):
        assert "disk" in counts, f"{desc['id']}: nothing offloaded to disk under {budget}, so the check proves nothing"
    return model


def cached_matrix(args: argparse.Namespace, key: dict, label: str, compute) -> np.ndarray:
    """`compute()`, or with `--rerank-cache DIR` the matrix an earlier process computed for exactly `key` (the
    checkpoint, revision, route, dtype, device, every prompt's ids, the head and the score activation), under the same
    library versions and the same generator file, byte for byte, which it saved there. The file's hash stands for the
    scoring code, so any edit to this file computes every matrix afresh. Each prompt is scored in its own batch-of-one
    forward, so a matrix computed in another process is the same matrix; this lets a run the memory watchdog stopped
    keep the configurations it finished. Every reuse is printed."""
    if args.rerank_cache is None:
        return compute()
    versions = {name: md.version(name) for name in ("torch", "transformers", "accelerate", "safetensors")}
    generator = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    keyed = {**key, "versions": versions, "generator": generator}
    digest = hashlib.sha256(json.dumps(keyed, sort_keys=True).encode()).hexdigest()[:16]
    name = f"{key['id'].replace('/', '__')}-{key['route']['kind']}-{key['dtype']}-{key['device']}-{digest}.npy"
    path = Path(args.rerank_cache) / name
    if path.exists():
        print(f"{label}: reused the matrix an earlier process saved as {path}", flush=True)
        return np.load(path)
    scores = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with open(partial, "wb") as fh:
        np.save(fh, scores)
    partial.replace(path)
    print(f"{label}: saved the matrix as {path}", flush=True)
    return scores


def prompt_route_scorer(desc: dict, args: argparse.Namespace, route: dict, ids: list[list[list[int]]], head: dict):
    """`score_at(dtype, device)` for `route`: the float32 matrix and every half-precision measurement run through
    the same route, whichever device they run on."""
    activation = desc["score_activation"]

    def score_at(dtype: torch.dtype, device: str) -> np.ndarray:
        label = f"{desc['id']} {route['kind']} {dtype} on {device}"
        key = {"id": desc["id"], "revision": args.revision, "route": {k: v for k, v in route.items() if k != "check"},
               "dtype": str(dtype).removeprefix("torch."), "device": device, "ids": ids, "head": head,
               "score_activation": activation}
        return cached_matrix(args, key, label, lambda: route_matrix(dtype, device, label))

    def route_matrix(dtype: torch.dtype, device: str, label: str) -> np.ndarray:
        if route["kind"] == "layerwise":
            return layerwise_scores(desc, args, dtype, device, ids, head, label)
        if route["kind"] == "plain":
            model = placed_model(desc, args, dtype, device)
            scores = prompt_rerank_scores(model, ids, head, activation, device, label)
        else:
            with tempfile.TemporaryDirectory(prefix="candding-offload-") as folder:
                model = offloaded_model(desc, args, dtype, device, route, folder)
                scores = prompt_rerank_scores(model, ids, head, activation, device, label)
        del model
        return scores

    return score_at


def prompt_reference_inputs(desc: dict, args: argparse.Namespace, texts: list[str]) -> dict:
    """The ids a prompt reranker's reference scores, with the facts each is checked against. Each prompt is the
    checkpoint's own chat template rendered with sentence-transformers' roles, encoded with the published
    `tokenizer.json` and no special tokens, and cut the way sentence-transformers cuts it. The head's two ids come
    from `1_LogitScore/config.json`, its unembedding from `config.json`'s `tie_word_embeddings` (absent reads as
    untied, as candding's `Qwen3Config` reads it), the default instruction from `config_sentence_transformers.json`,
    and the prefix and suffix lengths from the model card's own strings, each checked against what the descriptor
    states and what every rendered prompt starts and ends with. The head the meta records is the
    `1_LogitScore/config.json` one, kind and ids."""
    fetch = lambda name: Path(hf_hub_download(desc["id"], name, revision=args.revision))  # noqa: E731
    backend = HfTokenizer.from_file(str(fetch("tokenizer.json")))
    auto = AutoTokenizer.from_pretrained(desc["id"], revision=args.revision)
    assert auto.chat_template == fetch("chat_template.jinja").read_text(), f"{desc['id']}: another chat template"
    logit_score = json.loads(fetch("1_LogitScore/config.json").read_text())
    head = {"kind": "logit_score", "true_token_id": logit_score["true_token_id"], "false_token_id": logit_score["false_token_id"]}
    declared = rerank_head(desc, args)
    tied = json.loads(fetch("config.json").read_text()).get("tie_word_embeddings", False)
    unembedding = "tied" if tied else "untied"
    assert declared.get("unembedding") == unembedding, f"{desc['id']}: config.json's tie_word_embeddings is {tied}, the descriptor's unembedding {declared.get('unembedding')!r}"
    assert head == {k: v for k, v in declared.items() if k != "unembedding"}, f"{desc['id']}: 1_LogitScore/config.json says {head}, the descriptor {desc['head']}"
    settings = fetch("config_sentence_transformers.json")
    instruction = default_rerank_instruction(settings.parent)
    assert instruction == desc["input"]["default_instruction"], f"{desc['id']}: another default instruction"
    activation_fn = json.loads(settings.read_text())["activation_fn"]
    expected_activation = {"torch.nn.modules.linear.Identity": "identity", "torch.nn.modules.activation.Sigmoid": "sigmoid"}
    assert expected_activation[activation_fn] == desc["score_activation"], f"{desc['id']}: activation {activation_fn}"
    prefix, suffix = model_card_prompt_affixes(fetch("README.md").read_text())
    prefix_ids = backend.encode(prefix, add_special_tokens=False).ids
    suffix_ids = backend.encode(suffix, add_special_tokens=False).ids
    max_length = desc["default_max_length"]
    ids, truncated_pairs = [], []
    for i, query in enumerate(texts):
        row = []
        for j, document in enumerate(texts):
            full = backend.encode(render_rerank_prompt(auto, instruction, query, document), add_special_tokens=False).ids
            assert full[: len(prefix_ids)] == prefix_ids and full[-len(suffix_ids) :] == suffix_ids, f"pair [{i}, {j}]"
            kept = restore_prompt_suffix(full, max_length, suffix_ids)
            if len(kept) < len(full):
                truncated_pairs.append([i, j])
            row.append(kept)
        ids.append(row)
    return {
        "ids": ids,
        "truncated_pairs": truncated_pairs,
        "head": head,
        "input": {"kind": "prompt", "template": desc["input"]["template"], "default_instruction": instruction},
        "prompt": {"prefix_tokens": len(prefix_ids), "suffix_tokens": len(suffix_ids)},
    }


def score_prompt_reranker(desc: dict, args: argparse.Namespace, texts: list[str]) -> dict:
    """A prompt reranker's matrix, half-precision figures and fed ids, every run through the descriptor's
    `reference_route`, which the meta records."""
    route = reference_route(desc)
    inputs = prompt_reference_inputs(desc, args, texts)
    score_at = prompt_route_scorer(desc, args, route, inputs["ids"], inputs["head"])
    scores = score_at(DTYPES[args.dtype], "cpu")
    print(f"{desc['id']}: float32 on cpu scored {len(texts) ** 2} prompts through {route['kind']}", flush=True)
    return {
        **inputs,
        "scores": scores,
        "half_precision_max_abs": measure_rerank_half_precision(desc, scores, score_at),
        "reference_route": {key: value for key, value in route.items() if key != "check"},
    }


def check_prompt_route(desc: dict, args: argparse.Namespace, texts: list[str]) -> None:
    """`--route-check`: the proof that a route computes the plain load's reference. The route and the devices it
    measures come from the descriptor `--route-check` names, whose `reference_route.check` names the proxy
    checkpoint, `desc`, whose plain load fits the generating machine, and any budgets that make the route really
    offload there. For the float32 matrix and every half-precision configuration that descriptor measures, the proxy's
    81 prompts are scored through the plain load and through the route, and the two matrices must be bitwise equal;
    anything else raises. Writes no fixture."""
    routed = json.loads(Path(args.route_check).read_text())
    route = reference_route(routed)
    check = route["check"]
    assert check["model"] == desc["id"], f"--route-check names {check['model']}, the descriptor is {desc['id']}"
    assert route["kind"] != "plain", f"{routed['id']}: the plain route is the one it is checked against"
    checked = {key: value for key, value in route.items() if key != "check"}
    checked = validated_route(desc, {**checked, **check.get("overrides", {}), "require_disk": route["kind"] == "disk_offload"})
    inputs = prompt_reference_inputs(desc, args, texts)
    plain = prompt_route_scorer(desc, args, {"kind": "plain"}, inputs["ids"], inputs["head"])
    other = prompt_route_scorer(desc, args, checked, inputs["ids"], inputs["head"])
    configurations = [("float32", "cpu")] + [
        (name, device)
        for name, absent in half_precision_absences(routed).items()
        for device in RERANK_HALF_DEVICES
        if device not in absent
    ]
    unequal = []
    for name, device in configurations:
        dtype = torch.float32 if name == "float32" else RERANK_HALF_DTYPES[name]
        a, b = plain(dtype, device), other(dtype, device)
        equal = int((a == b).sum())
        worst = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max())
        print(f"route check {desc['id']} {name} on {device}: {checked['kind']} vs plain bitwise equal on {equal} of "
              f"{a.size} prompts, max abs {worst!r}", flush=True)
        if equal != a.size:
            unequal.append((name, device))
    if unequal:
        raise AssertionError(f"{checked['kind']} is not bitwise equal to the plain load for {unequal}")
    print(f"route check passed: {checked} equals the plain load bitwise on {desc['id']} for {configurations}")


def run_rerank(desc: dict, items: list[dict], args: argparse.Namespace) -> None:
    """The `--rerank` branch: one bare `transformers` model per checkpoint (never
    `sentence_transformers.cross_encoder.CrossEncoder` or `FlagEmbedding.FlagReranker`, either of which would apply
    its own default activation on top of whatever this function applies from `desc["score_activation"]`) over the
    full `n_inputs x n_inputs` cross product of `items` as (query, document) pairs, writing `rerank.safetensors`
    (one `scores` tensor) and `rerank_meta.json`. `desc` is one of the committed `scripts/rerank/<org>__<name>.json`
    files, which `just golden-rerank <id>` passes with the head, architecture, revision and environment each names,
    and carries `id`, `default_max_length`, `score_activation`, `input` and `head`. A segment-pair input runs
    `score_pair_reranker`, a prompt input `score_prompt_reranker` and a windowed input `score_windowed_reranker`,
    whose meta adds `window_tokens` and `windowed_pair`. `num_labels` is optional, needed only for a
    checkpoint whose own `config.json` declares neither `num_labels` nor `id2label`
    (`jinaai/jina-reranker-v1-tiny-en`'s own model card documents `num_labels=1` as required for exactly this
    reason).

    After the float32 matrix, each path scores the same pairs at float16 and bfloat16 and `rerank_meta.json`
    records each run's deviation as `half_precision_max_abs`, which is why `--dtype` must stay float32 here: the
    figures are defined against a float32 matrix. The float32 matrix is computed on the CPU and the half-precision
    runs on the CPU and MPS, whatever `--device` says, so `main` refuses any `--device` but `cpu` for `--rerank`
    and the meta records `cpu`. `pair_tokens` is every pair's length as its score was computed, summed over its
    windows for a windowed input, and `sample_pair` the ids of one pair of two different texts, the `multilingual`
    item as the query against the `code` item as the document, so the golden test comparing them id for id also sees
    which slot each text went to."""
    if args.head not in RERANK_HEADS:
        raise AssertionError(f"unreachable --head {args.head!r} for --rerank")
    if args.dtype != "float32":
        raise AssertionError(
            f"--rerank --dtype {args.dtype}: half_precision_max_abs is measured against a float32 score matrix"
        )
    texts = [item["text"] for item in items]
    names = [item["name"] for item in items]
    if args.route_check is not None:
        check_prompt_route(desc, args, texts)
        return
    scorers = {"pair": score_pair_reranker, "prompt": score_prompt_reranker, "windowed": score_windowed_reranker}
    result = scorers[desc["input"]["kind"]](desc, args, texts)
    ids = result["ids"]
    pair_tokens = [[len(pair) for pair in row] for row in ids]
    empty, long = names.index("empty"), names.index("long")
    query, document = names.index("multilingual"), names.index("code")

    commit = HfApi().model_info(desc["id"], revision=args.revision).sha
    out = FIXTURES / desc["id"].replace("/", "__")
    out.mkdir(parents=True, exist_ok=True)
    save_file({"scores": result["scores"]}, str(out / "rerank.safetensors"))
    meta = {
        "model_id": desc["id"],
        "revision": args.revision or "main",
        "commit": commit,
        "code_revision": args.code_revision,
        "head": result["head"],
        "score_activation": desc["score_activation"],
        "input": result["input"],
        "max_length": desc["default_max_length"],
        "n_inputs": len(texts),
        "dtype": args.dtype,
        "device": "cpu",
        "empty_tokens": pair_tokens[empty][empty],
        "long_tokens": pair_tokens[long][long],
        "pair_tokens": pair_tokens,
        "sample_pair": {"query": query, "document": document, "ids": ids[query][document]},
        "truncated_pairs": result["truncated_pairs"],
        "half_precision_max_abs": result["half_precision_max_abs"],
        "generated": dt.date.today().isoformat(),
        "versions": {k: md.version(k) for k in ("transformers", "torch", "safetensors")},
    }
    if "prompt" in result:
        meta["prompt"] = result["prompt"]
    for field in ("window_tokens", "windowed_pair"):
        if field in result:
            meta[field] = result[field]
    meta["reference_route"] = result["reference_route"]
    (out / "rerank_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"wrote {out} head={json.dumps(result['head'])} n={len(texts)} dtype={args.dtype} device={args.device} "
        f"truncated_pairs={len(result['truncated_pairs'])}/{len(texts) * len(texts)} "
        f"half_precision_max_abs={json.dumps(result['half_precision_max_abs'])}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--descriptor",
        required=True,
        help="JSON from `candding describe <id> --json`; with --sparse or --multi-vector, a hand-authored "
        '{"id": ..., "default_max_length": ...} instead — `describe` now reads all three registries and can emit '
        "a sparse-only or multi-vector-only descriptor too, but no recipe pipes one into either flag yet, so a "
        "hand-authored one is still the only path they accept",
    )
    parser.add_argument("--revision", default=None)
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="float32", help="bfloat16 only for models whose fp32 weights do not fit")
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--trust-remote-code", action="store_true", help="execute the repository's own modelling code; requires --architecture")
    parser.add_argument("--architecture", default=None, help="the class name model[0].auto_model must have after the load")
    parser.add_argument("--code-revision", default=None, help="commit of the repository auto_map points at, recorded in meta.json")
    parser.add_argument("--sparse", action="store_true", help="generate a sparse (CSR) reference instead of a dense one; requires --head and --architecture")
    parser.add_argument("--multi-vector", action="store_true", help="generate a multi-vector (matrix-per-input) reference instead of a dense one; requires --head and --architecture")
    parser.add_argument("--rerank", action="store_true", help="generate a rerank (query x document score matrix) reference instead of a dense one; requires --head and --architecture")
    parser.add_argument("--head", choices=sorted(SPARSE_HEADS | MULTI_VECTOR_HEADS | RERANK_HEADS), default=None, help="which sparse, multi-vector or rerank head this checkpoint runs; requires --sparse, --multi-vector or --rerank")
    parser.add_argument("--route-check", default=None, help="a scripts/rerank descriptor whose reference_route to check against the plain load on this descriptor's checkpoint, bitwise; requires --rerank and writes no fixture")
    parser.add_argument("--rerank-cache", default=None, help="a directory where a prompt reranker's run saves each finished score matrix and reuses one saved for exactly the same inputs, score activation, library versions and generator file, so a stopped run can resume; requires --rerank")
    args = parser.parse_args()
    if args.route_check is not None and not args.rerank:
        parser.error("--route-check requires --rerank: a route is how a rerank reference loads its model")
    if args.rerank_cache is not None and not args.rerank:
        parser.error("--rerank-cache requires --rerank: it holds a prompt reranker's score matrices")
    if args.trust_remote_code and not args.architecture:
        parser.error("--trust-remote-code requires --architecture: a repository whose remote code fails to import falls back to a stock architecture with randomly initialized tensors and encodes without erroring")
    if args.code_revision is not None and not args.trust_remote_code:
        parser.error("--code-revision requires --trust-remote-code: transformers drops the pin when no remote code is loaded, and meta.json would record a revision nothing read")
    if sum([args.sparse, args.multi_vector, args.rerank]) > 1:
        parser.error("--sparse, --multi-vector and --rerank are mutually exclusive: a run writes one fixture shape at a time")
    if (args.sparse or args.multi_vector or args.rerank) and args.head is None:
        parser.error("--sparse/--multi-vector/--rerank requires --head")
    if args.head is not None and not (args.sparse or args.multi_vector or args.rerank):
        parser.error("--head requires --sparse, --multi-vector or --rerank")
    if args.sparse and args.head not in SPARSE_HEADS:
        parser.error(f"--sparse requires a sparse --head ({sorted(SPARSE_HEADS)}), got {args.head!r}")
    if args.multi_vector and args.head not in MULTI_VECTOR_HEADS:
        parser.error(f"--multi-vector requires a multi-vector --head ({sorted(MULTI_VECTOR_HEADS)}), got {args.head!r}")
    if args.rerank and args.head not in RERANK_HEADS:
        parser.error(f"--rerank requires a rerank --head ({sorted(RERANK_HEADS)}), got {args.head!r}")
    if args.rerank and args.device != "cpu":
        parser.error(f"--rerank computes its float32 matrix on the cpu whatever --device says; --device {args.device} would be recorded in rerank_meta.json for a matrix it never ran on")
    if (args.sparse or args.multi_vector or args.rerank) and not args.architecture:
        parser.error("--sparse/--multi-vector/--rerank requires --architecture: the loaded class name is the only guard against a silently substituted stock or randomly initialized architecture")
    desc = json.loads(Path(args.descriptor).read_text())
    items = json.loads((FIXTURES / "inputs.json").read_text())["items"]
    sts = json.loads((FIXTURES / "stsb_mini.json").read_text())

    torch.manual_seed(0)
    if args.sparse:
        run_sparse(desc, items, sts, args)
        return
    if args.multi_vector:
        run_multi_vector(desc, items, args)
        return
    if args.rerank:
        run_rerank(desc, items, args)
        return
    model_kwargs: dict[str, object] = {"dtype": DTYPES[args.dtype]}
    config_kwargs: dict[str, object] = {}
    if args.code_revision is not None:
        # sentence-transformers loads the config through its own AutoConfig call, which needs the pin as well.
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
