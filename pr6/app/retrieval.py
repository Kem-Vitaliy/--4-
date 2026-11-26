"""Публічний пошук та складання обмеженого контексту."""
from dataclasses import dataclass
import os

from . import embeddings, index, keyword
from .documents import Chunk

SEARCH_TOP_K = int(os.getenv("RAG_SEARCH_TOP_K", "15"))
CONTEXT_TOP_K = int(os.getenv("RAG_CONTEXT_TOP_K", "4"))
TOKEN_BUDGET = int(os.getenv("RAG_TOKEN_BUDGET", "3500"))
ALLOWED_FILTERS = {"category", "product"}
PUBLIC = {"audience": "клієнти", "status": "чинний"}


@dataclass
class Source:
    ref: int
    score: float
    chunk: Chunk

    def render(self) -> str:
        meta = self.chunk.metadata
        return (f"[{self.ref}] {meta['title']} | {meta['section']} | "
                f"редакція {meta['updated']}\n{self.chunk.text}")


def load_search():
    stored = index.load()
    if stored.model_name != embeddings.MODEL_NAME or stored.vectors.shape[1] != embeddings.DIMENSIONS:
        raise ValueError("Індекс не відповідає налаштуванням ембедінгів.")
    ids = index.matching(stored.chunks, PUBLIC)
    public = index.build([stored.chunks[i] for i in ids], stored.vectors[ids], stored.model_name)
    return public, keyword.build(public.chunks)


def find(question: str, store, lexical, filters: dict) -> list[index.Hit]:
    if filters.keys() - ALLOWED_FILTERS:
        raise ValueError("Доступні фільтри за категорією та товаром.")
    scope = {**filters, **PUBLIC}
    vector = embeddings.embed_query(question)
    hits = index.search(store, vector, SEARCH_TOP_K, scope)
    words = keyword.search(lexical, question, SEARCH_TOP_K, scope)
    positions = {(hit.chunk.source, hit.chunk.metadata["chunk"]): i
                 for i, hit in enumerate(words, 1)}
    weighted = []
    for i, hit in enumerate(hits, 1):
        key = (hit.chunk.source, hit.chunk.metadata["chunk"])
        score = 1 / (20 + i)
        if key in positions:
            score += 0.5 / (20 + positions[key])
        weighted.append((score, hit))
    return [hit for _, hit in sorted(weighted, key=lambda item: item[0], reverse=True)]


def token_cost(text: str) -> int:
    return (len(text) + 1) // 2 + 8


def select(hits: list[index.Hit], available: int, limit: int = CONTEXT_TOP_K) -> list[Source]:
    sources = []
    for hit in hits:
        if len(sources) >= limit:
            break
        if any(hit.chunk.metadata.get(key) != value for key, value in PUBLIC.items()):
            continue
        source = Source(len(sources) + 1, hit.score, hit.chunk)
        cost = token_cost(source.render())
        if cost <= available:
            sources.append(source)
            available -= cost
    return sources
