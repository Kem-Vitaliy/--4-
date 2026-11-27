"""Локальний потік з регульованою затримкою та збоями."""
import asyncio
import os
import random
import re

from .base import Chunk, ProviderError, Result


class MockProvider:
    name = "mock"
    model = "sample-template"

    def __init__(self, fallback=False):
        self.fallback = fallback
        self.attempt = 0

    async def stream(self, request):
        self.attempt += 1
        delay = float(os.getenv("MOCK_DELAY_MS", "40")) / 1000
        first = float(os.getenv("MOCK_FIRST_DELAY_MS", "600")) / 1000
        rate = float(os.getenv("MOCK_FAILURE_RATE", "0"))
        fail_first = int(os.getenv("MOCK_FAIL_FIRST", "0"))
        fail = not self.fallback and (self.attempt <= fail_first or random.random() < rate)
        kind = os.getenv("MOCK_FAILURE_KIND", "unavailable")
        if not self.fallback:
            await asyncio.sleep(first)
        if fail and kind not in {"mid_stream", "idle_timeout"}:
            after = float(os.getenv("MOCK_RETRY_AFTER", "1")) if kind == "rate_limit" else None
            raise ProviderError(kind, f"Імітація збою: {kind}.",
                                retryable=kind in {"unavailable", "rate_limit", "timeout"}, retry_after=after)
        text = request.metadata.get("reply_example", "")
        for i, piece in enumerate(re.findall(r"(?:\S+\s*){1,4}", text)):
            if i and not self.fallback:
                await asyncio.sleep(3600 if fail and kind == "idle_timeout" else delay)
            if fail and kind == "mid_stream" and i == 2:
                raise ProviderError("unavailable", "Потік перервався після фрагмента.", retryable=True)
            yield Chunk(piece)
        yield Chunk("", finish_reason="stop")

    async def complete(self, request):
        parts = [chunk.text async for chunk in self.stream(request)]
        return Result("".join(parts), self.name, self.model, finish_reason="stop")
