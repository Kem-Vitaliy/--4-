"""Демо-вхід, сеанс і підтвердження повернення."""
from dataclasses import dataclass, field
from pathlib import Path
from secrets import token_urlsafe
from threading import Lock
from time import monotonic

from fastapi import Cookie, FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

from shop import service
from . import assistant, llm, tools

app = FastAPI(title="Помічник клієнта — ПР8")
INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"
TTL = 3600


@dataclass
class Session:
    customer: str
    expires: float
    drafts: dict = field(default_factory=dict)
    lock: Lock = field(default_factory=Lock)


sessions: dict[str, Session] = {}
sessions_lock = Lock()


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Login(Request):
    customer_id: str


class Ask(Request):
    question: str = Field(max_length=2000)


class Confirmation(Request):
    draft_id: str = Field(max_length=64)


def session_for(token):
    with sessions_lock:
        session = sessions.get(token)
    if session is None or session.expires < monotonic():
        raise HTTPException(401, "Оберіть демо-клієнта.")
    return session


@app.get("/", response_class=HTMLResponse)
def page():
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/customers")
def customers():
    return service.list_customers()


@app.get("/api/tools")
def tools_list():
    return tools.specs()


@app.post("/api/session")
def login(body: Login, response: Response, shop_session: str | None = Cookie(default=None)):
    if body.customer_id not in {item["customer_id"] for item in service.list_customers()}:
        raise HTTPException(404, "Невідомий демо-клієнт.")
    token = token_urlsafe(24)
    now = monotonic()
    with sessions_lock:
        for expired in [key for key, value in sessions.items() if value.expires <= now]:
            sessions.pop(expired)
        sessions.pop(shop_session, None)
        if len(sessions) >= 256:
            sessions.pop(next(iter(sessions)))
        sessions[token] = Session(body.customer_id, now + TTL)
    response.set_cookie("shop_session", token, max_age=TTL, httponly=True, samesite="strict")
    return {"ok": True}


@app.post("/api/ask")
def ask(body: Ask, shop_session: str | None = Cookie(default=None)):
    session = session_for(shop_session)
    try:
        result = assistant.answer(body.question, session.customer)
    except llm.ModelError as error:
        raise HTTPException(error.status, str(error)) from error
    proposal = result.pop("proposal")
    if proposal:
        draft_id = token_urlsafe(24)
        with session.lock:
            if len(session.drafts) >= 20:
                session.drafts.pop(next(iter(session.drafts)))
            session.drafts[draft_id] = proposal
        result["confirmation"] = {"draft_id": draft_id, **proposal,
            "reason_label": service.RETURN_REASONS[proposal["reason"]]}
    return result


@app.post("/api/returns/confirm")
def confirm(body: Confirmation, shop_session: str | None = Cookie(default=None)):
    session = session_for(shop_session)
    with session.lock:
        proposal = session.drafts.get(body.draft_id)
        if proposal is None:
            raise HTTPException(404, "Чернетку не знайдено в цьому сеансі.")
        try:
            return tools.confirm(tools.Context(session.customer), proposal)
        except service.ShopError as error:
            status = {"unavailable": 503, "not_found": 404, "forbidden": 403,
                      "invalid_request": 422, "policy": 409, "conflict": 409}
            raise HTTPException(status.get(error.code, 502), str(error)) from error
