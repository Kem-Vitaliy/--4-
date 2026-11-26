"""Веб-сторінка та серверні діалоги для одного процесу FastAPI."""
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

from . import llm

app = FastAPI(title="Помічник служби підтримки — ПР4")
INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"
CONTEXT_FILE = Path(__file__).resolve().parents[1] / "context.md"


@dataclass
class Conversation:
    history: list[dict] = field(default_factory=list)
    lock: Lock = field(default_factory=Lock)


conversations: OrderedDict[UUID, Conversation] = OrderedDict()
registry_lock = Lock()
MAX_CONVERSATIONS = 256


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(max_length=4000)
    conversation_id: UUID | None = None


def load_context() -> str:
    return CONTEXT_FILE.read_text(encoding="utf-8")


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.post("/api/chat")
def api_chat(payload: ChatRequest):
    message = payload.message.strip()
    if not message:
        raise HTTPException(422, "Напишіть повідомлення.")
    conversation_id = payload.conversation_id or uuid4()
    with registry_lock:
        if payload.conversation_id is None:
            conversation = Conversation()
        else:
            conversation = conversations.get(conversation_id)
            if conversation is None:
                raise HTTPException(404, "Діалог завершено. Почніть новий діалог.")
            conversations.move_to_end(conversation_id)

    with conversation.lock:
        try:
            response = llm.ask(message, conversation.history, load_context())
        except llm.LLMError as error:
            raise HTTPException(error.status, str(error)) from error
        except OSError as error:
            raise HTTPException(503, "Правила магазину недоступні.") from error

        conversation.history = llm.fit_budget(
            [
                *conversation.history,
                {"role": "user", "content": message},
                {"role": "assistant", "content": response["result"]["reply"]},
            ],
            llm.TOKEN_BUDGET,
        )
        with registry_lock:
            conversations[conversation_id] = conversation
            conversations.move_to_end(conversation_id)
            if len(conversations) > MAX_CONVERSATIONS:
                conversations.popitem(last=False)
    return {"conversation_id": conversation_id, **response}
