"""Індекс зберігає нормалізовані вектори й метадані в одному файлі."""
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .documents import Chunk

INDEX_DIR = Path(__file__).resolve().parents[1] / "index"
DEFAULT_TOP_K = int(os.getenv("SEARCH_TOP_K", "5"))
_threshold = os.getenv("SIMILARITY_THRESHOLD", "0.64").strip()
SIMILARITY_THRESHOLD = float(_threshold) if _threshold else None
FILTER_FIELDS = {"category", "product", "audience", "status"}


@dataclass
class Hit:
    chunk: Chunk
    score: float


@dataclass
class SearchIndex:
    chunks: list[Chunk]
    vectors: np.ndarray
    model_name: str

    def __len__(self) -> int:
        return len(self.chunks)


def normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError("Вектори повинні мати коректну ненульову норму.")
    return vectors / norms


def build(chunks: list[Chunk], vectors: np.ndarray, model_name: str) -> SearchIndex:
    vectors = np.asarray(vectors, dtype=np.float32)
    if not chunks or vectors.ndim != 2 or vectors.shape[0] != len(chunks) or not vectors.shape[1]:
        raise ValueError("Матриця векторів не відповідає фрагментам.")
    return SearchIndex(chunks, normalize(vectors), model_name)


def save(index: SearchIndex, path: Path = INDEX_DIR) -> None:
    path.mkdir(parents=True, exist_ok=True)
    metadata = json.dumps({
        "version": 1, "model": index.model_name,
        "chunks": [asdict(chunk) for chunk in index.chunks],
    }, ensure_ascii=False)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path, suffix=".npz", delete=False) as stream:
            temporary = Path(stream.name)
            np.savez_compressed(stream, vectors=index.vectors, metadata=metadata)
        temporary.replace(path / "search.npz")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)



def load(path: Path = INDEX_DIR) -> SearchIndex:
    with np.load(path / "search.npz", allow_pickle=False) as data:
        meta = json.loads(data["metadata"].item())
        if meta["version"] != 1:
            raise ValueError("Непідтримуваний формат індексу.")
        return build([Chunk(**chunk) for chunk in meta["chunks"]], data["vectors"], meta["model"])


def matching(chunks: list[Chunk], filters: dict | None) -> list[int]:
    filters = filters or {}
    unknown = filters.keys() - FILTER_FIELDS
    if unknown:
        raise ValueError(f"Невідомий фільтр: {', '.join(sorted(unknown))}.")
    return [
        i for i, chunk in enumerate(chunks)
        if all(chunk.metadata.get(key) == value for key, value in filters.items())
    ]


def rank(chunks: list[Chunk], positions: list[int], scores: np.ndarray, top_k: int) -> list[Hit]:
    order = np.argsort(-scores, kind="stable")[:top_k]
    return [Hit(chunks[positions[i]], float(scores[i])) for i in order]


def search(index: SearchIndex, query_vector: np.ndarray, top_k: int = DEFAULT_TOP_K,
           filters: dict | None = None, threshold: float | None = SIMILARITY_THRESHOLD) -> list[Hit]:
    positions = matching(index.chunks, filters)
    if not positions:
        return []
    if query_vector.shape != (index.vectors.shape[1],):
        raise ValueError("Розмірність запиту не відповідає індексу.")
    scores = np.clip(index.vectors[positions] @ normalize(query_vector), -1, 1)
    if threshold is not None:
        keep = scores >= threshold
        positions = [position for position, allowed in zip(positions, keep) if allowed]
        scores = scores[keep]
    return rank(index.chunks, positions, scores, top_k)
