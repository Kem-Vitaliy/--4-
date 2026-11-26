"""Конвеєр від питання до перевіреної відповіді з джерелами."""
import logging
from time import perf_counter

from . import embeddings, llm, retrieval, schema

logger = logging.getLogger(__name__)
MISSING = "У базі знань немає достатньої інформації для відповіді на це питання."


class AnswerError(RuntimeError):
    def __init__(self, message: str, status: int, evidence: dict | None = None):
        super().__init__(message)
        self.status = status
        self.evidence = evidence or {}


def initialize():
    return retrieval.load_search()


def status(search) -> dict:
    if search is None:
        return {"ready": False, "hint": "Виконайте python ingest.py і перезапустіть застосунок."}
    store, _ = search
    return {"ready": True, "model": store.model_name, "chunks": len(store),
            "documents": len({chunk.source for chunk in store.chunks})}


def serialize(source: retrieval.Source) -> dict:
    return {"ref": source.ref, "source": source.chunk.source, "metadata": source.chunk.metadata,
            "text": source.chunk.text, "score": source.score}


def answer(question: str, search, filters: dict, *, limit: int = retrieval.CONTEXT_TOP_K) -> dict:
    question = question.strip()
    if not question:
        raise AnswerError("Введіть питання.", 422)
    if filters.keys() - retrieval.ALLOWED_FILTERS:
        raise AnswerError("Доступні фільтри за категорією та товаром.", 422)
    if search is None:
        raise AnswerError(status(search)["hint"], 503)

    started = perf_counter()
    store, lexical = search
    try:
        hits = retrieval.find(question, store, lexical, filters)
    except embeddings.EmbeddingError as error:
        raise AnswerError(str(error), 502) from error
    except ValueError as error:
        raise AnswerError("Не вдалося виконати пошук. Перевірте індекс.", 502) from error

    fixed = sum(map(retrieval.token_cost, (llm.SYSTEM, llm.SCHEMA_TEXT, question, "Уривки бази знань:")))
    budget = retrieval.TOKEN_BUDGET - llm.MAX_TOKENS - fixed
    if budget <= 0:
        raise AnswerError("Питання перевищує бюджет контексту.", 413)
    sources = retrieval.select(hits, budget, limit)
    response = {
        "answer": MISSING, "found": False, "sources": [],
        "retrieved": [serialize(source) for source in sources],
        "model": None, "elapsed": {"retrieval": perf_counter() - started}, "usage": None,
    }
    if not sources:
        return response
    context = "\n\n".join(source.render() for source in sources)
    started = perf_counter()
    try:
        completion = llm.generate(question, context)
    except llm.ModelError as error:
        raise AnswerError(str(error), error.status, response) from error
    response.update(model=completion["model"], usage=completion["usage"])
    response["elapsed"]["generation"] = perf_counter() - started
    try:
        result = schema.validate(completion["raw"], sources)
    except ValueError as error:
        logger.warning("Відповідь Gemini відхилено: %s", type(error).__name__)
        raise AnswerError("Не вдалося перевірити відповідь або джерела.", 502, response) from error
    if result.found:
        labels = {source.ref: source for source in sources}
        response.update(answer=result.answer, found=True, sources=[
            serialize(labels[ref])
            for ref in result.citations
        ])
    return response
