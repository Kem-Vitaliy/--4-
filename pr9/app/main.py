"""HTTP-інтерфейс клієнта й навчальної черги оператора."""
from contextlib import asynccontextmanager
from dataclasses import asdict
from hashlib import sha256
from hmac import new as sign
import os
from pathlib import Path
from secrets import compare_digest, token_urlsafe
from typing import Literal

from fastapi import Cookie, FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field
from shop import service

from . import llm, store, workflow

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"
OPERATOR_SESSION = token_urlsafe(32)
CUSTOMER_SIGNING_KEY = token_urlsafe(32).encode()


@asynccontextmanager
async def lifespan(app):
    workflow.restore()
    yield


app = FastAPI(title="Звернення клієнтів — ПР9", lifespan=lifespan)


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Customer(Body):
    customer_id: str


class RequestIn(Body):
    text: str = Field(max_length=1800)
    mode: Literal["workflow", "agent"] = "workflow"


class Decision(Body):
    approve: bool
    comment: str = Field(default="", max_length=400)


class Operator(Body):
    code: str = Field(max_length=128)


def check_op(token):
    if not token or not compare_digest(token.encode(), OPERATOR_SESSION.encode()):
        raise HTTPException(401, "Увійдіть як оператор.")


def public(run):
    return {**asdict(run), "mode": "workflow", "limits": workflow.limits()}


@app.get("/", response_class=HTMLResponse)
def page():
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/customers")
def customers():
    return service.list_customers()


@app.post("/api/operator")
def operator(body: Operator, response: Response):
    expected = os.getenv("OPERATOR_CODE", "demo")
    if not compare_digest(body.code.encode(), expected.encode()):
        raise HTTPException(403, "Неправильний код оператора.")
    response.set_cookie("pr9_operator", OPERATOR_SESSION, httponly=True, samesite="strict")
    return {"ok": True}


def customer_signature(customer_id):
    return sign(CUSTOMER_SIGNING_KEY, customer_id.encode(), sha256).hexdigest()


@app.post("/api/session")
def select_customer(body: Customer, response: Response):
    if body.customer_id not in {r["customer_id"] for r in service.list_customers()}:
        raise HTTPException(404, "Невідомий демо-клієнт.")
    token = f"{body.customer_id}.{customer_signature(body.customer_id)}"
    response.set_cookie("pr9_customer", token, httponly=True, samesite="strict")
    return {"ok": True}


@app.post("/api/requests")
def create(body: RequestIn, pr9_customer: str | None = Cookie(default=None)):
    customer, _, signature = (pr9_customer or "").partition(".")
    if not customer or not compare_digest(signature.encode(), customer_signature(customer).encode()):
        raise HTTPException(401, "Оберіть демо-клієнта.")
    if not body.text.strip():
        raise HTTPException(422, "Введіть текст звернення.")
    if body.mode == "workflow":
        return public(workflow.start(body.text, customer))
    try:
        return {**workflow.agent_answer(body.text, customer), "mode": "agent"}
    except llm.ModelError as error:
        raise HTTPException(error.status, str(error)) from error

@app.get("/api/runs")
def runs(status: str | None = None, pr9_operator: str | None = Cookie(default=None)):
    check_op(pr9_operator)
    return [public(run) for run in store.list_runs(status)]


@app.get("/api/runs/{run_id}")
def run_detail(run_id: str, pr9_operator: str | None = Cookie(default=None)):
    check_op(pr9_operator)
    try:
        return public(store.load(run_id))
    except KeyError as error:
        raise HTTPException(404, "Звернення не знайдено.") from error


@app.post("/api/runs/{run_id}/decision")
def decide(run_id: str, body: Decision, pr9_operator: str | None = Cookie(default=None)):
    check_op(pr9_operator)
    try:
        return public(workflow.resume(run_id, body.approve, body.comment.strip()))
    except KeyError as error:
        raise HTTPException(404, "Звернення не знайдено.") from error
