"""Локальна перевірка структури відповіді та посилань."""
import re

from pydantic import BaseModel, ConfigDict, Field


class Response(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    answer: str = Field(min_length=1, max_length=2000)
    found: bool
    citations: list[int]


def validate(raw: str, sources) -> Response:
    result = Response.model_validate_json(raw)
    refs = set(result.citations)
    available = {source.ref for source in sources}
    inline = {int(n) for n in re.findall(r"\[([0-9]+)\]", result.answer)}
    if not result.answer.strip() or result.found != bool(refs):
        raise ValueError("Відповідь і джерела суперечать одне одному.")
    if len(refs) != len(result.citations) or not inline <= refs <= available:
        raise ValueError("Посилання відсутнє в контексті або повторюється.")
    return result
