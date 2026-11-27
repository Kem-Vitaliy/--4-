"""Асинхронний шлюз: таймаути, повтори, черга та запасний варіант."""
import asyncio
from contextlib import aclosing
from dataclasses import dataclass, asdict
import logging
import os
from pathlib import Path
import random

from dotenv import load_dotenv

from . import budget, cache, costs
from .providers.base import ProviderError, Result
from .providers.mock import MockProvider

load_dotenv(Path(__file__).resolve().parents[1] / ".env")


@dataclass(frozen=True)
class Settings:
    provider: str = "mock"
    fallback: str = "none"
    model: str = "gemini-3.5-flash-lite"
    timeout: float = 12.0
    idle_timeout: float = 5.0
    total_timeout: float = 40.0
    max_attempts: int = 3
    backoff_base: float = 0.5
    backoff_max: float = 8.0
    max_concurrent: int = 2


def configuration():
    defaults = Settings()
    names = {"max_concurrent": "MAX_CONCURRENT", "total_timeout": "TOTAL_TIMEOUT",
             "idle_timeout": "IDLE_TIMEOUT", "max_attempts": "MAX_ATTEMPTS"}
    values = {}
    for key, default in asdict(defaults).items():
        value = os.getenv("LLM_" + names.get(key, key.upper()), str(default))
        values[key] = type(default)(value)
    return Settings(**values)


log = logging.getLogger("pr11.gateway")
counts = {"hits": 0, "misses": 0, "bypassed": 0}
warned_days = set()


def cache_status():
    return {**cache.settings(), **counts}


class Gateway:
    def __init__(self, config, factory=None):
        if min(config.timeout, config.idle_timeout, config.total_timeout,
               config.max_attempts, config.max_concurrent) <= 0:
            raise ValueError("Ліміти шлюзу повинні бути додатними.")
        self.config = config
        self.slots = asyncio.Semaphore(config.max_concurrent)
        self.factory = factory or self.make_provider

    def make_provider(self, name, request, fallback):
        if name == "mock":
            return MockProvider(fallback)
        from .providers.openai_compat import OpenAICompatProvider
        return OpenAICompatProvider((request.model or self.config.model) if name == "openai" else name)

    async def attempt(self, provider, request, delta):
        parts, usage, finish = [], None, None
        idle_deadline = None
        loop = asyncio.get_running_loop()
        try:
            async with asyncio.timeout(self.config.timeout):
                async with aclosing(provider.stream(request)) as stream:
                    while True:
                        try:
                            if idle_deadline is not None:
                                async with asyncio.timeout_at(idle_deadline):
                                    chunk = await anext(stream)
                            else:
                                chunk = await anext(stream)
                        except StopAsyncIteration:
                            break
                        except TimeoutError as error:
                            raise ProviderError("idle_timeout", "Потік перестав надсилати фрагменти.",
                                                retryable=True) from error
                        if chunk.text:
                            idle_deadline = loop.time() + self.config.idle_timeout
                            parts.append(chunk.text)
                            delta(chunk.text)
                        usage = chunk.usage if chunk.usage is not None else usage
                        finish = chunk.finish_reason or finish
        except TimeoutError as error:
            raise ProviderError("attempt_timeout", "Вичерпано час однієї спроби.", retryable=True) from error
        if finish == "length":
            raise ProviderError("truncated", "Відповідь обрізано лімітом генерації.")
        if finish not in {"stop", None}:
            raise ProviderError("bad_response", "Провайдер не завершив відповідь коректно.")
        if not parts or finish is None:
            raise ProviderError("unavailable", "Потік завершився без повної відповіді.", retryable=True)
        return Result("".join(parts), provider.name, provider.model, usage, finish)

    async def tracked_attempt(self, provider, request, delta, notify, attempt, fallback, key, queued):
        loop = asyncio.get_running_loop()
        reserved_usage = costs.estimate(request, reserve=True)
        try:
            reservation = budget.reserve(costs.calculate(provider.name, reserved_usage))
        except ProviderError as error:
            log.warning("budget.denied", extra={**self.fields(request, key), "kind": error.kind,
                                                "reset_at": error.reset_at})
            raise
        notify({"status":"running","attempt":attempt,"provider":provider.name,
                "model":provider.model,"fallback":fallback,"reset":True})
        started = loop.time()
        first = None
        seen = []
        result = None
        kind = None

        def observe(text):
            nonlocal first
            if first is None:
                first = loop.time() - started
            seen.append(text)
            delta(text)

        try:
            result = await self.attempt(provider, request, observe)
            return result
        except asyncio.CancelledError:
            kind = "cancelled"
            raise
        except ProviderError as error:
            kind = error.kind
            raise
        except Exception:
            kind = "unknown"
            raise
        finally:
            reported = result.usage if result is not None else None
            if kind in {"auth", "bad_request", "rate_limit"}:
                usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            else:
                usage = reported or (reserved_usage if kind and provider.name != "mock" else
                                     costs.estimate(request, "".join(seen)))
            units = costs.calculate(provider.name, usage)
            budget.settle(reservation, units)
            cost = costs.usd(units)
            load = budget.status()
            if load["warning"] and load["date"] not in warned_days:
                warned_days.add(load["date"])
                log.warning("budget.warning", extra={**self.fields(request,key), "budget":load})
            info = {"cost":cost, "cost_estimated":reported is None, "usage":usage}
            notify({"account": info})
            log.info("llm.attempt", extra={**self.fields(request,key), **info,
                "provider":provider.name,"model":result.model if result else provider.model,
                "attempt":attempt,"fallback":fallback,"status":"ok" if result else "failed",
                "kind":kind,"first_token":first,"elapsed":loop.time()-started,"queued":queued})

    @staticmethod
    def fields(request, key):
        metadata = request.metadata
        return {"draft_id":metadata.get("draft_id"), "client":metadata.get("client"),
                "prompt_version":metadata.get("prompt_version"), "cache_key":key}

    async def generate(self, request, delta, notify, started=None):
        cfg = self.config
        loop = asyncio.get_running_loop()
        deadline = (loop.time() if started is None else started) + cfg.total_timeout
        primary = self.factory(cfg.provider, request, False)
        key = cache.key_for(request, primary.name, primary.model, request.metadata.get("prompt_version"))
        enabled = cache.settings()["enabled"]
        fresh = request.metadata.get("fresh",False)
        try:
            async with asyncio.timeout_at(deadline):
                if enabled and not fresh:
                    async with cache.singleflight(key):
                        saved = cache.get(key)
                        if saved:
                            counts["hits"] += 1
                            log.info("cache.hit", extra=self.fields(request,key))
                            notify({"status":"running","provider":saved.provider,"model":saved.model,
                                    "cached":True,"reset":True})
                            delta(saved.text)
                            return Result(saved.text,saved.provider,saved.model,cached=True)
                        counts["misses"] += 1
                        log.info("cache.miss", extra=self.fields(request,key))
                        return await self.run(primary, request, delta, notify, deadline, key, True)
                counts["bypassed"] += 1
                log.info("cache.bypass", extra={**self.fields(request,key),"fresh":fresh,"enabled":enabled})
                return await self.run(primary, request, delta, notify, deadline, key, enabled)
        except TimeoutError as error:
            raise ProviderError("total_timeout", "Вичерпано загальний час генерації.", retryable=True) from error

    async def run(self, primary, request, delta, notify, deadline, key, write_cache):
        cfg = self.config
        loop = asyncio.get_running_loop()
        for i in range(1, cfg.max_attempts + 1):
            try:
                queued = loop.time()
                async with self.slots:
                    result = await self.tracked_attempt(primary,request,delta,notify,i,False,key,loop.time()-queued)
                if write_cache:
                    cache.put(key,result)
                return result
            except ProviderError as error:
                last = error
                if error.kind == "budget":
                    raise
                notify({"status":"running","attempt":i,"provider":primary.name,
                        "kind":error.kind,"detail":error.message})
                if not error.retryable or i == cfg.max_attempts:
                    break
                backoff = min(cfg.backoff_max, cfg.backoff_base * 2 ** (i - 1)) * random.uniform(.5,1.5)
                pause = max(backoff, error.retry_after or 0)
                log.warning("llm.retry", extra={**self.fields(request,key),"attempt":i,"kind":error.kind,
                            "pause":pause,"skipped":pause >= deadline-loop.time()})
                if pause >= deadline-loop.time():
                    break
                notify({"status":"queued","detail":"Очікування перед повтором.","retry_in":pause,"kind":error.kind})
                await asyncio.sleep(pause)
        if cfg.fallback == "none":
            raise last
        backup = self.factory(cfg.fallback, request, True)
        queued = loop.time()
        async with self.slots:
            return await self.tracked_attempt(backup,request,delta,notify,i+1,True,key,loop.time()-queued)


default = Gateway(configuration())


def settings():
    return asdict(default.config)
