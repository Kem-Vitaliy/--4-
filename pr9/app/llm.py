"""Клієнт Gemini для розмови з інструментами."""
from functools import lru_cache
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI

load_dotenv(Path(__file__).resolve().parents[1] / ".env")
MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
TIMEOUT = float(os.getenv("LLM_TIMEOUT", "30"))
MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "800"))


class ModelError(RuntimeError):
    def __init__(self, message, status):
        super().__init__(message)
        self.status = status


@lru_cache(maxsize=1)
def client():
    key = os.getenv("LLM_API_KEY")
    if not key:
        raise ModelError("Додайте LLM_API_KEY у .env.", 503)
    return OpenAI(api_key=key, timeout=TIMEOUT, max_retries=0,
        base_url=os.getenv("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"))


def complete(messages, specs, *, allow_tools):
    try:
        result = client().chat.completions.create(
            model=MODEL, temperature=0, max_tokens=MAX_TOKENS, messages=messages,
            tools=specs, tool_choice="auto" if allow_tools else "none",
        )
    except APITimeoutError as error:
        raise ModelError("Модель не відповіла вчасно.", 504) from error
    except APIConnectionError as error:
        raise ModelError("Не вдалося підключитися до моделі.", 503) from error
    except APIStatusError as error:
        code = error.status_code
        text = {
            401: "Перевірте ключ Gemini.", 403: "Ключ не має доступу до Gemini.",
            429: "Перевищено ліміт Gemini. Спробуйте пізніше.",
        }.get(code, f"Gemini не обробив запит (HTTP {code}).")
        raise ModelError(text, 429 if code == 429 else 503 if code in (401, 403) or code >= 500 else 502) from error
    if not result.choices:
        raise ModelError("Модель не повернула відповіді.", 502)
    return result.choices[0].message.model_dump(exclude_none=True), result.model or MODEL, result.usage


def structured(system, payload, schema, *, max_tokens, timeout):
    """Виконати один мовний крок без інструментів."""
    import json
    try:
        response = client().chat.completions.create(
            model=MODEL, temperature=0, max_tokens=max_tokens, timeout=timeout,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
            response_format={"type": "json_schema", "json_schema": {
                "name": schema.__name__, "strict": True, "schema": schema.model_json_schema(),
            }},
        )
    except APITimeoutError as error:
        raise ModelError("Мовний крок перевищив час очікування.", 504) from error
    except APIConnectionError as error:
        raise ModelError("Модель недоступна.", 503) from error
    except APIStatusError as error:
        raise ModelError(f"Gemini повернув HTTP {error.status_code}.", error.status_code) from error
    raw = response.choices[0].message.content if response.choices else ""
    usage = response.usage.model_dump() if response.usage else {}
    return raw or "", usage
