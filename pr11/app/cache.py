"""Кеш відповідей з TTL і чергою для однакового ключа."""
import asyncio
from contextlib import asynccontextmanager
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import time

from .providers.base import Result

_entries = {}
_locks = {}
_loaded = None


def settings():
    return {"enabled": os.getenv("CACHE_ENABLED", "1") != "0",
            "ttl_seconds": float(os.getenv("CACHE_TTL_SECONDS", "3600")),
            "max_entries": int(os.getenv("CACHE_MAX_ENTRIES", "500"))}


def key_for(request, provider, model, version):
    payload = {"provider":provider,"model":model,"version":version,"messages":request.messages,
               "max_tokens":request.max_tokens,"temperature":request.temperature}
    if provider == "mock":
        payload["mock_template"] = request.metadata.get("reply_example")
    if provider != "mock":
        payload["endpoint"] = os.getenv("LLM_BASE_URL")
    return hashlib.sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()


def load():
    global _loaded
    name = os.getenv("CACHE_FILE", "state/cache.json")
    if name != _loaded:
        _entries.clear()
        if name and Path(name).is_file():
            _entries.update(json.loads(Path(name).read_text(encoding="utf-8")))
        _loaded = name
    return name


def get(key):
    load()
    entry = _entries.get(key)
    if entry and entry["expires"] > time():
        return Result(**entry["result"])
    _entries.pop(key,None)
    return None


def put(key, result):
    file = load()
    cfg = settings()
    now = time()
    for stale in [k for k,v in _entries.items() if v["expires"] <= now]:
        del _entries[stale]
    _entries.pop(key,None)
    _entries[key] = {"expires":now+cfg["ttl_seconds"],"result":asdict(result)}
    while len(_entries)>max(0,cfg["max_entries"]):
        del _entries[next(iter(_entries))]
    if file:
        path = Path(file)
        path.parent.mkdir(parents=True,exist_ok=True)
        with NamedTemporaryFile(mode="w",encoding="utf-8",dir=path.parent,delete=False) as stream:
            tmp = Path(stream.name)
            json.dump(_entries,stream,ensure_ascii=False)
        try:
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


@asynccontextmanager
async def singleflight(key):
    lock, count = _locks.get(key,(asyncio.Lock(),0))
    _locks[key] = (lock,count+1)
    try:
        async with lock:
            yield
    finally:
        _, count = _locks[key]
        if count == 1:
            del _locks[key]
        else:
            _locks[key] = (lock,count-1)
