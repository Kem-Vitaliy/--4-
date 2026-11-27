"""Один асинхронний адаптер OpenAI-сумісного API."""
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from functools import lru_cache
import os

from openai import APIError, APIConnectionError, APITimeoutError, APIStatusError, AsyncOpenAI

from .base import Chunk, ProviderError, Result


@lru_cache(maxsize=1)
def client():
    key = os.getenv("LLM_API_KEY")
    if not key:
        raise ProviderError("auth", "Налаштуйте ключ API провайдера.")
    return AsyncOpenAI(api_key=key, max_retries=0,
        base_url=os.getenv("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"))


def retry_after(error):
    value = error.response.headers.get("Retry-After")
    if not value:
        return None
    try:
        return max(0, float(value))
    except ValueError:
        try:
            return max(0, (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds())
        except (ValueError, TypeError, OverflowError):
            return None


class OpenAICompatProvider:
    name = "openai"

    def __init__(self, model):
        self.model = model or "gemini-3.5-flash-lite"

    async def stream(self, request):
        try:
            stream = await client().chat.completions.create(
                model=self.model, messages=request.messages, temperature=request.temperature,
                max_tokens=request.max_tokens, stream=True, stream_options={"include_usage": True},
            )
            async with stream:
                async for item in stream:
                    self.model = item.model or self.model
                    choice = item.choices[0] if item.choices else None
                    yield Chunk((choice.delta.content or "") if choice else "",
                                item.usage.model_dump() if item.usage else None,
                                choice.finish_reason if choice else None)
        except APITimeoutError as error:
            raise ProviderError("timeout", "Провайдер не відповів вчасно.", retryable=True) from error
        except APIConnectionError as error:
            raise ProviderError("unavailable", "Звʼязок із провайдером перервано.", retryable=True) from error
        except APIStatusError as error:
            status = error.status_code
            if status == 429:
                raise ProviderError("rate_limit", "Провайдер обмежив частоту.",
                                    retryable=True, retry_after=retry_after(error)) from error
            if status in {401, 403}:
                raise ProviderError("auth", "Провайдер відхилив доступ.") from error
            if status >= 500:
                raise ProviderError("unavailable", "Сервіс провайдера тимчасово недоступний.", retryable=True) from error
            raise ProviderError("bad_request", f"Провайдер відхилив запит (HTTP {status}).") from error
        except APIError as error:
            raise ProviderError("bad_response", "Провайдер повернув некоректну відповідь.") from error

    async def complete(self, request):
        parts, usage, finish = [], None, None
        async for chunk in self.stream(request):
            parts.append(chunk.text)
            usage = chunk.usage or usage
            finish = chunk.finish_reason or finish
        return Result("".join(parts), self.name, self.model, usage, finish)
