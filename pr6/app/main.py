"""Веб-інтерфейс помічника."""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from . import rag

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.search = rag.initialize()
    except (OSError, ValueError, KeyError, TypeError) as error:
        app.state.search = None
        print(f"Індекс не завантажено: {type(error).__name__}. {rag.status(None)['hint']}")
    yield


app = FastAPI(title="Помічник за базою знань — ПР6", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(max_length=2000)
    filters: dict[str, str] = Field(default_factory=dict)


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/status")
def api_status() -> dict:
    return rag.status(app.state.search)


@app.post("/api/ask")
def api_ask(payload: AskRequest) -> dict:
    try:
        return rag.answer(payload.question, app.state.search, payload.filters)
    except rag.AnswerError as error:
        raise HTTPException(error.status, str(error)) from error
