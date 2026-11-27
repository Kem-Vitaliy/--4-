"""Шар HTTP й потік подій чернеток."""
from contextlib import asynccontextmanager
import json
import logging
from hashlib import blake2b
from secrets import token_bytes
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException

from . import budget, costs, drafting, gateway, jobs, limits, samples, telemetry


@asynccontextmanager
async def lifespan(app):
    telemetry.setup()
    yield
    await jobs.shutdown()


app = FastAPI(title="Помічник оператора — ПР10", lifespan=lifespan)
INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"

log = logging.getLogger("pr11.http")
SALT = token_bytes(32)


@app.middleware("http")
async def request_trace(request, call_next):
    request_id = telemetry.new_request_id()
    token = telemetry.request_id_var.set(request_id)
    try:
        try:
            response = await call_next(request)
        except Exception:
            response = issue(500,"unknown","Сталася внутрішня помилка.")
        response.headers["X-Request-ID"] = request_id
        log.info("http.request", extra={"method":request.method,
             "route":getattr(request.scope.get("route"),"path","unknown"),"status":response.status_code})
        return response
    finally:
        telemetry.request_id_var.reset(token)



class DraftIn(BaseModel):
    request_id: str = Field(min_length=1, max_length=32)
    client: str = Field(default="anonymous", max_length=64)
    fresh: bool = False


def issue(status, kind, message, retryable=False, retry_after=None):
    body = {"kind": kind, "message": message, "retryable": retryable,
            "request_id": telemetry.request_id_var.get() or uuid4().hex}
    headers = {"Retry-After": str(retry_after)} if retry_after is not None else {}
    return JSONResponse({"error": body}, status_code=status, headers=headers)


@app.exception_handler(RequestValidationError)
async def invalid(request, error):
    return issue(422, "invalid_request", "Перевірте поля запиту.")


@app.exception_handler(HTTPException)
async def http_error(request, error):
    return issue(error.status_code, "http_error", "Маршрут або метод недоступний.")


@app.exception_handler(Exception)
async def internal_error(request, error):
    return issue(500, "unknown", "Сталася внутрішня помилка.")


@app.get("/", response_class=HTMLResponse)
async def page():
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/health")
async def api_health():
    return {"gateway":gateway.settings(),"limits":limits.settings(),"cache":gateway.cache_status(),
            "budget":{"daily_usd":costs.usd(budget.limit())},"prompt_version":drafting.version(),
            **telemetry.settings()}


@app.get("/api/usage")
async def usage():
    info=budget.status()
    return {"budget":{**info,"day":info["date"],"resets_at":info["reset_at"],
            "exceeded":info["remaining"]<=0},"cache":gateway.cache_status()}


@app.get("/api/requests")
async def api_requests():
    return [samples.public(sample) for sample in samples.all_samples()]


@app.post("/api/drafts", status_code=202)
async def api_create(payload: DraftIn, request: Request):
    sample = samples.get(payload.request_id)
    if sample is None:
        return issue(404, "not_found", "Звернення не знайдено.")
    try:
        address = request.client.host if request.client else "localhost"
        client = blake2b(address.encode(),key=SALT,digest_size=12).hexdigest()
        limits.acquire(client)
        return jobs.snapshot(jobs.start(sample, client, payload.fresh))
    except limits.RateLimited as error:
        return issue(429, "rate_limit", "Ліміт замовлень вичерпано.", True, error.retry_after)
    except jobs.QueueFull:
        return issue(503, "queue_full", "Черга заповнена. Спробуйте пізніше.", True, 1)


@app.get("/api/drafts")
async def api_drafts():
    return [jobs.snapshot(draft) for draft in jobs.list_drafts()]


@app.get("/api/drafts/{draft_id}")
async def api_draft(draft_id: str):
    draft = jobs.get(draft_id)
    return jobs.snapshot(draft) if draft else issue(404, "not_found", "Чернетку не знайдено.")


@app.get("/api/drafts/{draft_id}/events")
async def api_events(draft_id: str, request: Request):
    if jobs.get(draft_id) is None:
        return issue(404, "not_found", "Чернетку не знайдено.")
    try:
        since = max(0, int(request.headers.get("last-event-id", "0")))
    except ValueError:
        since = 0

    async def stream():
        async for event in jobs.subscribe(draft_id, since):
            if event is None:
                yield ": ping\n\n"
            else:
                data = json.dumps(event["data"], ensure_ascii=False)
                yield f"id: {event['id']}\nevent: {event['event']}\ndata: {data}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/drafts/{draft_id}/cancel")
async def api_cancel(draft_id: str):
    try:
        return jobs.snapshot(jobs.cancel(draft_id))
    except KeyError:
        return issue(404, "not_found", "Чернетку не знайдено.")
    except ValueError as error:
        return issue(409, "conflict", str(error))
