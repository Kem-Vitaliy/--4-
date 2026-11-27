"""Асинхронний шлюз: таймаути, повтори, черга та запасний варіант."""
import asyncio
from contextlib import aclosing
from dataclasses import dataclass, asdict
import os
from pathlib import Path
import random

from dotenv import load_dotenv

from .providers.base import ProviderError, Result
from .providers.mock import MockProvider

load_dotenv(Path(__file__).resolve().parents[1] / ".env")


@dataclass(frozen=True)
class Settings:
    provider: str = "mock"
    fallback: str = "none"
    model: str = "gemini-3.5-flash-lite"
    timeout: float = 12
    idle_timeout: float = 5
    total_timeout: float = 40
    max_attempts: int = 3
    backoff_base: float = 0.5
    backoff_max: float = 8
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

    async def generate(self, request, delta, notify, started=None):
        cfg = self.config
        loop = asyncio.get_running_loop()
        deadline = (loop.time() if started is None else started) + cfg.total_timeout
        try:
            async with asyncio.timeout_at(deadline):
                primary = self.factory(cfg.provider, request, False)
                for i in range(1, cfg.max_attempts + 1):
                    try:
                        async with self.slots:
                            notify({"status": "running", "attempt": i, "provider": primary.name,
                                    "model": primary.model, "fallback": False, "reset": True})
                            return await self.attempt(primary, request, delta)
                    except ProviderError as error:
                        last = error
                        notify({"status": "running", "attempt": i, "provider": primary.name,
                                "kind": error.kind, "detail": error.message})
                        if not error.retryable or i == cfg.max_attempts:
                            break
                        backoff = min(cfg.backoff_max, cfg.backoff_base * 2 ** (i - 1)) * random.uniform(.5, 1.5)
                        pause = max(backoff, error.retry_after or 0)
                        if pause >= deadline - loop.time():
                            notify({"status": "running", "kind": "retry_after_budget",
                                    "detail": "Пауза не вміщується в загальний бюджет.", "retry_in": pause})
                            break
                        notify({"status": "queued", "detail": "Очікування перед повтором.",
                                "retry_in": pause, "kind": error.kind})
                        await asyncio.sleep(pause)
                if cfg.fallback == "none":
                    raise last
                backup = self.factory(cfg.fallback, request, True)
                async with self.slots:
                    notify({"status": "running", "attempt": i + 1, "provider": backup.name,
                            "model": backup.model, "fallback": True, "reset": True})
                    return await self.attempt(backup, request, delta)
        except TimeoutError as error:
            raise ProviderError("total_timeout", "Вичерпано загальний час генерації.", retryable=True) from error


default = Gateway(configuration())


def settings():
    return asdict(default.config)
