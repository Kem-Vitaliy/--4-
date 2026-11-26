"""Публічна сторінка пошуку і FastAPI-ендпоінти."""
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from . import embeddings, index, keyword

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.public_index = None
    app.state.hint = "Виконайте python ingest.py і перезапустіть застосунок."
    try:
        stored = index.load()
        if stored.model_name != embeddings.MODEL_NAME or stored.vectors.shape[1] != embeddings.DIMENSIONS:
            raise ValueError("Індекс збудовано з іншими параметрами моделі.")
        positions = index.matching(stored.chunks, {"audience": "клієнти"})
        public = index.build([stored.chunks[i] for i in positions], stored.vectors[positions], stored.model_name)
        app.state.keyword_index = keyword.build(public.chunks)
        app.state.public_index = public
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Індекс не завантажено: {type(error).__name__}. {app.state.hint}")
    yield


app = FastAPI(title="Пошук у базі знань — ПР5", lifespan=lifespan)


class SearchRequest(BaseModel):
    query: str = Field(max_length=2000)
    mode: str = "both"
    top_k: int = Field(default=index.DEFAULT_TOP_K, ge=1, le=50)
    filters: dict[str, str] = Field(default_factory=dict)
    threshold: float | None = Field(default=None, ge=-1, le=1)


def hit_to_dict(hit: index.Hit) -> dict:
    return {"score": hit.score, "text": hit.chunk.text, "source": hit.chunk.source,
            "metadata": hit.chunk.metadata}


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/status")
def api_status() -> dict:
    idx = app.state.public_index
    if idx is None:
        return {"ready": False, "hint": app.state.hint}
    return {
        "ready": True,
        "chunks": len(idx),
        "documents": len({chunk.source for chunk in idx.chunks}),
        "model": idx.model_name,
        "top_k": index.DEFAULT_TOP_K,
        "threshold": index.SIMILARITY_THRESHOLD,
    }


@app.post("/api/search")
def api_search(payload: SearchRequest) -> dict:
    query = payload.query.strip()
    if not query:
        raise HTTPException(422, "Введіть пошуковий запит.")
    if payload.mode not in {"semantic", "keyword", "both"}:
        raise HTTPException(422, "Невідомий режим пошуку.")
    unknown = payload.filters.keys() - index.FILTER_FIELDS
    if unknown:
        raise HTTPException(422, f"Невідомий фільтр: {', '.join(sorted(unknown))}.")
    if payload.filters.get("audience", "клієнти") != "клієнти":
        raise HTTPException(403, "Пошук доступний лише в клієнтських документах.")
    idx = app.state.public_index
    if idx is None:
        raise HTTPException(503, app.state.hint)

    filters = {"status": "чинний", **payload.filters}
    result: dict = {"query": query, "semantic": None, "keyword": None, "elapsed": {}}
    if payload.mode in {"semantic", "both"}:
        started = perf_counter()
        try:
            vector = embeddings.embed_query(query)
            threshold = payload.threshold if payload.threshold is not None else index.SIMILARITY_THRESHOLD
            hits = index.search(idx, vector, payload.top_k, filters, threshold)
        except embeddings.EmbeddingError as error:
            raise HTTPException(502, str(error)) from error
        except ValueError as error:
            raise HTTPException(502, "Не вдалося використати ембедінг для пошуку.") from error
        result["elapsed"]["semantic"] = perf_counter() - started
        result["semantic"] = [hit_to_dict(hit) for hit in hits]
    if payload.mode in {"keyword", "both"}:
        started = perf_counter()
        hits = keyword.search(app.state.keyword_index, query, payload.top_k, filters)
        result["elapsed"]["keyword"] = perf_counter() - started
        result["keyword"] = [hit_to_dict(hit) for hit in hits]
    return result
