"""Контракт відповіді помічника та її валідація."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


class SupportReply(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    reply: Annotated[str, StringConstraints(strip_whitespace=True), Field(min_length=1, max_length=1000)]
    topic: Literal["delivery", "payment", "returns", "warranty", "other"]
    grounded: bool
    needs_clarification: bool
    escalate: bool
    order_number: Annotated[str, Field(pattern=r"^[0-9]{6}$")] | None


def output_schema() -> dict:
    return SupportReply.model_json_schema()


def validate(raw: str) -> dict:
    return SupportReply.model_validate_json(raw).model_dump()
