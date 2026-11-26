"""Перевірені результати мовних кроків."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Parsed(Strict):
    route: Literal["return", "cancel", "status", "other", "multiple"]
    order_id: str | None
    item: str | None = Field(max_length=100)
    quantity: int | None = Field(ge=1, le=50)
    reason: Literal["not_suitable", "defect", "wrong_item", "damaged"] | None


class Reply(Strict):
    introduction: Literal["Дякуємо за звернення.", "Інформація щодо вашого звернення:"]
    fact: str = Field(min_length=1, max_length=1500)
