from collections.abc import Sequence
from os import PathLike
from typing import Any, Literal, final

import numpy as np
import numpy.typing as npt
from typing_extensions import Self, TypeAlias

_Device: TypeAlias = Literal["auto", "cpu", "metal", "cuda"]
_Dtype: TypeAlias = Literal["f32", "f16", "bf16"]
_Kind: TypeAlias = Literal["dense", "sparse", "multi_vector", "rerank"]

__all__ = [
    "Bm25TextEmbedding",
    "CanddingError",
    "ImageEmbedding",
    "MultiVectorImageEmbedding",
    "MultiVectorTextEmbedding",
    "SparseEmbedding",
    "SparseTextEmbedding",
    "TextCrossEncoder",
    "TextEmbedding",
    "__version__",
    "describe",
    "list_models",
]

__version__: str

class CanddingError(Exception):
    kind: str

@final
class ImageEmbedding:
    def __new__(
        cls,
        model_id: str,
        *,
        device: _Device = "auto",
        dtype: _Dtype | None = None,
        batch_size: int | None = None,
        revision: str | None = None,
        normalize: bool = True,
    ) -> Self: ...
    def embed(
        self, paths: Sequence[str | PathLike[str]], *, batch_size: int | None = None
    ) -> npt.NDArray[np.float32]: ...
    @property
    def dim(self) -> int: ...
    @property
    def device(self) -> str: ...
    @property
    def dtype(self) -> str: ...
    @property
    def weights_dtype(self) -> str: ...

@final
class SparseEmbedding:
    @property
    def indices(self) -> npt.NDArray[np.uint32]: ...
    @property
    def values(self) -> npt.NDArray[np.float32]: ...
    def dot(self, other: SparseEmbedding) -> float: ...
    def __len__(self) -> int: ...

@final
class TextEmbedding:
    def __new__(
        cls,
        model_id: str,
        *,
        device: _Device = "auto",
        dtype: _Dtype | None = None,
        max_length: int | None = None,
        batch_size: int | None = None,
        revision: str | None = None,
        normalize: bool = True,
    ) -> Self: ...
    def embed(
        self,
        texts: Sequence[str],
        *,
        task: str | None = None,
        dim: int | None = None,
        batch_size: int | None = None,
    ) -> npt.NDArray[np.float32]: ...
    def query_embed(
        self,
        texts: Sequence[str],
        *,
        instruction: str | None = None,
        dim: int | None = None,
        batch_size: int | None = None,
    ) -> npt.NDArray[np.float32]: ...
    def passage_embed(
        self, texts: Sequence[str], *, dim: int | None = None, batch_size: int | None = None
    ) -> npt.NDArray[np.float32]: ...
    def token_count(self, texts: Sequence[str], *, task: str | None = None) -> list[int]: ...
    def query_token_count(self, texts: Sequence[str], *, instruction: str | None = None) -> list[int]: ...
    def passage_token_count(self, texts: Sequence[str]) -> list[int]: ...
    @property
    def dim(self) -> int: ...
    @property
    def max_length(self) -> int: ...
    @property
    def device(self) -> str: ...
    @property
    def dtype(self) -> str: ...
    @property
    def weights_dtype(self) -> str: ...
    @property
    def descriptor(self) -> dict[str, Any]: ...

@final
class SparseTextEmbedding:
    def __new__(
        cls,
        model_id: str,
        *,
        device: _Device = "auto",
        dtype: _Dtype | None = None,
        max_length: int | None = None,
        batch_size: int | None = None,
        revision: str | None = None,
    ) -> Self: ...
    def embed(self, texts: Sequence[str], *, batch_size: int | None = None) -> list[SparseEmbedding]: ...
    def query_embed(self, texts: Sequence[str], *, batch_size: int | None = None) -> list[SparseEmbedding]: ...
    def passage_embed(self, texts: Sequence[str], *, batch_size: int | None = None) -> list[SparseEmbedding]: ...
    def token_count(self, texts: Sequence[str]) -> list[int]: ...
    @property
    def max_length(self) -> int: ...
    @property
    def device(self) -> str: ...
    @property
    def dtype(self) -> str: ...
    @property
    def weights_dtype(self) -> str: ...
    @property
    def descriptor(self) -> dict[str, Any]: ...

@final
class Bm25TextEmbedding:
    def __new__(cls, model_id: str = "Qdrant/bm25") -> Self: ...
    def embed(self, texts: Sequence[str]) -> list[SparseEmbedding]: ...
    def query_embed(self, texts: Sequence[str]) -> list[SparseEmbedding]: ...
    def passage_embed(self, texts: Sequence[str]) -> list[SparseEmbedding]: ...
    @property
    def descriptor(self) -> dict[str, Any]: ...

@final
class MultiVectorImageEmbedding:
    def __new__(
        cls,
        model_id: str,
        *,
        device: _Device = "auto",
        dtype: _Dtype | None = None,
        max_length: int | None = None,
        batch_size: int | None = None,
        revision: str | None = None,
    ) -> Self: ...
    def embed(
        self, paths: Sequence[str | PathLike[str]], *, batch_size: int | None = None
    ) -> list[npt.NDArray[np.float32]]: ...
    def query_embed(self, texts: Sequence[str], *, batch_size: int | None = None) -> list[npt.NDArray[np.float32]]: ...
    def query_token_count(self, texts: Sequence[str]) -> list[int]: ...
    def score(self, query: npt.NDArray[np.float32], document: npt.NDArray[np.float32]) -> float: ...
    @property
    def dim(self) -> int: ...
    @property
    def max_length(self) -> int: ...
    @property
    def device(self) -> str: ...
    @property
    def dtype(self) -> str: ...
    @property
    def weights_dtype(self) -> str: ...
    @property
    def compute_dtype(self) -> str: ...
    @property
    def descriptor(self) -> dict[str, Any]: ...

@final
class MultiVectorTextEmbedding:
    def __new__(
        cls,
        model_id: str,
        *,
        device: _Device = "auto",
        dtype: _Dtype | None = None,
        max_length: int | None = None,
        batch_size: int | None = None,
        revision: str | None = None,
        normalize: bool = True,
    ) -> Self: ...
    def embed(self, texts: Sequence[str], *, batch_size: int | None = None) -> list[npt.NDArray[np.float32]]: ...
    def query_embed(self, texts: Sequence[str], *, batch_size: int | None = None) -> list[npt.NDArray[np.float32]]: ...
    def passage_embed(
        self, texts: Sequence[str], *, batch_size: int | None = None
    ) -> list[npt.NDArray[np.float32]]: ...
    def token_count(self, texts: Sequence[str]) -> list[int]: ...
    def score(self, query: npt.NDArray[np.float32], document: npt.NDArray[np.float32]) -> float: ...
    @property
    def max_length(self) -> int: ...
    @property
    def device(self) -> str: ...
    @property
    def dtype(self) -> str: ...
    @property
    def weights_dtype(self) -> str: ...
    @property
    def descriptor(self) -> dict[str, Any]: ...

@final
class TextCrossEncoder:
    def __new__(
        cls,
        model_id: str,
        *,
        device: _Device = "auto",
        dtype: _Dtype | None = None,
        max_length: int | None = None,
        batch_size: int | None = None,
        revision: str | None = None,
    ) -> Self: ...
    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        instruction: str | None = None,
        batch_size: int | None = None,
    ) -> list[tuple[int, float]]: ...
    def pair_token_count(
        self, query: str, documents: Sequence[str], *, instruction: str | None = None
    ) -> list[int]: ...
    def pair_window_count(self, query: str, documents: Sequence[str]) -> list[int]: ...
    @property
    def max_length(self) -> int: ...
    @property
    def device(self) -> str: ...
    @property
    def dtype(self) -> str: ...
    @property
    def weights_dtype(self) -> str: ...
    @property
    def descriptor(self) -> dict[str, Any]: ...

def list_models(kind: _Kind | None = None) -> list[dict[str, Any]]: ...
def describe(model_id: str) -> dict[str, dict[str, Any]]: ...
