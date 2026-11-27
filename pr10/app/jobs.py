"""Фонові чернетки й журнал подій одного процесу."""
import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
from uuid import uuid4

from . import drafting, gateway
from .providers.base import ProviderError

TERMINAL = {"done", "failed", "cancelled"}
MAX_DRAFTS = 200


@dataclass
class Draft:
    draft_id: str
    request_id: str
    client: str
    status: str = "queued"
    text: str = ""
    attempts: int = 0
    provider: str | None = None
    model: str | None = None
    fallback: bool = False
    error: dict | None = None
    usage: dict | None = None
    elapsed: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""
    events: list[dict] = field(default_factory=list)


class QueueFull(RuntimeError):
    pass


_drafts = {}
_tasks = {}
_notifications = {}
_started = {}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get(draft_id):
    return _drafts.get(draft_id)


def list_drafts(limit=50):
    return list(reversed(_drafts.values()))[:limit]


def snapshot(draft):
    return {key: value for key, value in vars(draft).items() if key != "events"} | {"events": len(draft.events)}


def emit(draft, event, data):
    draft.events.append({"id": len(draft.events) + 1, "event": event, "data": data})
    draft.updated_at = now()
    old = _notifications[draft.draft_id]
    _notifications[draft.draft_id] = asyncio.Event()
    old.set()


async def subscribe(draft_id, since=0, heartbeat=8):
    while (draft := get(draft_id)) is not None:
        pending = draft.events[since:]
        if pending:
            since += len(pending)
            for event in pending:
                yield event
        elif draft.status in TERMINAL:
            return
        else:
            signal = _notifications[draft_id]
            try:
                await asyncio.wait_for(signal.wait(), heartbeat)
            except TimeoutError:
                yield None


def start(sample, client):
    if len(_drafts) >= MAX_DRAFTS:
        for key, old in tuple(_drafts.items()):
            if old.status in TERMINAL:
                del _drafts[key], _notifications[key], _started[key]
                break
        else:
            raise QueueFull
    loop = asyncio.get_running_loop()
    draft = Draft(uuid4().hex, sample["id"], client, created_at=now(), updated_at=now())
    _drafts[draft.draft_id] = draft
    _notifications[draft.draft_id] = asyncio.Event()
    _started[draft.draft_id] = loop.time()
    emit(draft, "status", {"status": "queued", "detail": "Чекає місця для генерації."})
    task = asyncio.create_task(work(draft, sample))
    _tasks[draft.draft_id] = task
    task.add_done_callback(lambda done: _tasks.pop(draft.draft_id, None))
    return draft


async def work(draft, sample):
    loop = asyncio.get_running_loop()
    started = _started[draft.draft_id]

    def delta(text):
        if draft.status in TERMINAL:
            return
        draft.elapsed.setdefault("first_token", loop.time() - started)
        draft.text += text
        emit(draft, "delta", {"text": text, "elapsed": dict(draft.elapsed)})

    def notify(info):
        if draft.status in TERMINAL:
            return
        for name in ("status", "provider", "model", "fallback"):
            if name in info:
                setattr(draft, name, info[name])
        draft.attempts = info.get("attempt", draft.attempts)
        if info.get("reset"):
            draft.text = ""
        emit(draft, "status", info)

    try:
        result = await gateway.default.generate(drafting.build_request(sample), delta, notify, started)
        if draft.status in TERMINAL:
            return
        warnings = drafting.check(result.text, sample)
        draft.status = "done"
        draft.text, draft.provider, draft.model = result.text, result.provider, result.model
        draft.usage, draft.warnings = result.usage, warnings
        draft.elapsed["total"] = loop.time() - started
        emit(draft, "done", {k: snapshot(draft)[k] for k in (
            "text", "provider", "model", "usage", "elapsed", "attempts", "fallback", "warnings",
        )})
    except asyncio.CancelledError:
        if draft.status not in TERMINAL:
            mark_cancelled(draft)
        raise
    except Exception as error:
        if draft.status not in TERMINAL:
            if not isinstance(error, ProviderError):
                error = ProviderError("unknown", "Сталася внутрішня помилка генерації.")
            draft.error = {"kind": error.kind, "message": error.message,
                           "retryable": error.retryable, "request_id": draft.draft_id}
            draft.status = "failed"
            draft.elapsed["total"] = loop.time() - started
            emit(draft, "error", {**draft.error, "elapsed": dict(draft.elapsed),
                                  "attempts": draft.attempts})


def mark_cancelled(draft):
    draft.status = "cancelled"
    draft.elapsed["total"] = asyncio.get_running_loop().time() - _started[draft.draft_id]
    emit(draft, "cancelled", {"elapsed": dict(draft.elapsed), "attempts": draft.attempts})


def cancel(draft_id):
    draft = get(draft_id)
    if draft is None:
        raise KeyError(draft_id)
    if draft.status in TERMINAL:
        raise ValueError("Чернетку вже завершено.")
    mark_cancelled(draft)
    _tasks[draft_id].cancel()
    return draft


async def shutdown():
    active = list(_tasks.values())
    for key in tuple(_tasks):
        draft = get(key)
        if draft and draft.status not in TERMINAL:
            cancel(key)
    if active:
        await asyncio.gather(*active, return_exceptions=True)
