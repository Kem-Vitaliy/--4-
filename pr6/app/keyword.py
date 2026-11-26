"""BM25 з однаковою токенізацією фрагментів і запитів."""
from dataclasses import dataclass
import re
import unicodedata

import numpy as np
from rank_bm25 import BM25Okapi

from .documents import Chunk
from .index import DEFAULT_TOP_K, Hit, matching, rank

WORD = re.compile(r"[^\W_]+(?:['-][^\W_]+)*")


@dataclass
class KeywordIndex:
    chunks: list[Chunk]
    model: BM25Okapi


def tokenize(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    normalized = normalized.translate(str.maketrans({"ʼ": "'", "’": "'", "‘": "'", "‑": "-", "–": "-"}))
    return WORD.findall(normalized)


def build(chunks: list[Chunk]) -> KeywordIndex:
    return KeywordIndex(chunks, BM25Okapi([tokenize(chunk.text) for chunk in chunks]))


def search(index: KeywordIndex, query: str, top_k: int = DEFAULT_TOP_K,
           filters: dict | None = None) -> list[Hit]:
    positions = matching(index.chunks, filters)
    tokens = list(dict.fromkeys(tokenize(query)))
    if not positions or not tokens:
        return []
    scores = index.model.get_batch_scores(tokens, positions)
    relevant = [(i, score) for i, score in zip(positions, scores) if score > 0]
    if not relevant:
        return []
    return rank(index.chunks, [i for i, _ in relevant], np.asarray([score for _, score in relevant]), top_k)
