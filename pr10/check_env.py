"""Пробний потік через той самий шлюз, що використовує вебзастосунок."""
import asyncio
from dataclasses import replace
import json
from pathlib import Path
import sys

from app import drafting, gateway, samples
from app.providers.base import ProviderError


async def measure(real=False):
    config = gateway.default.config
    if real:
        config = replace(config, provider="openai", fallback="none")
    runner = gateway.Gateway(config)
    rows = []
    chosen = samples.all_samples()[:5 if real else 1]
    for sample in chosen:
        clock = asyncio.get_running_loop()
        start = clock.time()
        first = None
        events = []

        def delta(text):
            nonlocal first
            if first is None:
                first = clock.time() - start

        try:
            result = await runner.generate(drafting.build_request(sample), delta, events.append, start)
            row = {"id": sample["id"], "status": "done", "first": first,
                   "total": clock.time() - start, "usage": result.usage, "events": events}
        except ProviderError as error:
            row = {"id": sample["id"], "status": "failed", "kind": error.kind,
                   "first": first, "total": clock.time() - start, "events": events}
        rows.append(row)
        print(sample["id"], row["status"], "TTFT", row["first"], "total", round(row["total"], 3))
    if real:
        path = Path(__file__).resolve().parent / "eval/gemini.json"
        path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if all(row["status"] == "done" for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(measure("--real" in sys.argv)))
