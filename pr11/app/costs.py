"""Тарифи і оцінювання у цілих мільярдних частках долара."""
from decimal import Decimal, ROUND_CEILING
import json
import os

SCALE = 10**9


def rate(name, default):
    return Decimal(os.getenv(name) or default)


def to_units(dollars):
    return int((Decimal(dollars) * SCALE).to_integral_value(rounding=ROUND_CEILING))


def usd(units):
    return units / SCALE


def calculate(provider, usage):
    if provider == "mock" and os.getenv("MOCK_BILLABLE", "1") == "0":
        return 0
    input_rate = rate("LLM_PRICE_INPUT_PER_1M", "0.30")
    output_rate = rate("LLM_PRICE_OUTPUT_PER_1M", "2.50")
    cached_rate = rate("LLM_PRICE_CACHED_INPUT_PER_1M", "0.03")
    cached = min(usage["prompt_tokens"], (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    value = ((usage["prompt_tokens"] - cached) * input_rate +
             cached * cached_rate + usage["completion_tokens"] * output_rate)
    return to_units(value / 10**6)


def estimate(request, text="", *, reserve=False):
    raw = json.dumps(request.messages,ensure_ascii=False,separators=(",",":")).encode()
    count = len(raw) + 256 if reserve else (len(raw) + 2) // 3 + 12
    output = request.max_tokens if reserve else (len(text.encode()) + 2) // 3
    return {"prompt_tokens": count, "completion_tokens": output, "total_tokens": count + output}
