"""Підготовка, вилучення, перевірки і рішення."""
from dataclasses import dataclass
from time import perf_counter

from . import images, llm, rules


@dataclass
class Result:
    decision: str
    reasons: list[str]
    document: dict
    issues: list[rules.Issue]
    image: dict
    model: str
    elapsed: dict
    usage: dict | None


def decide(document: dict, issues: list[rules.Issue]) -> tuple[str, list[str]]:
    if document["document_type"] != "рахунок":
        return "reject", ["Документ не розпізнано як рахунок на оплату."]
    if not any((document["number"], document["supplier"]["code"], document["items"], document["total"])):
        return "reject", ["Ключові дані не читаються. Потрібен новий знімок."]
    if issues:
        return "review", [f"{issue.field} — {issue.message}" for issue in issues]
    return "auto", ["Реквізити та арифметика пройшли автоматичні перевірки."]


def process(content: bytes, max_side: int = images.IMAGE_MAX_SIDE) -> Result:
    started = perf_counter()
    prepared = images.prepare(content, max_side)
    prepared_at = perf_counter()
    result = llm.extract(prepared)
    extracted_at = perf_counter()
    document = result["document"]
    issues = rules.check(document)
    decision, reasons = decide(document, issues)
    return Result(decision, reasons, document, issues,
                  {"original": prepared.original, "sent": prepared.sent},
                  result["model"], {"prepare": prepared_at - started,
                  "extraction": extracted_at - prepared_at, "checks": perf_counter() - extracted_at},
                  result["usage"])
