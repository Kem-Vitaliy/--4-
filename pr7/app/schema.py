"""Типи вилучених полів. Невидимі значення позначаються null."""
from typing import Literal
from pydantic import BaseModel, ConfigDict


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Party(Record):
    name: str | None
    code: str | None


class Supplier(Party):
    iban: str | None


class Line(Record):
    name: str | None
    unit: str | None
    quantity: str | None
    price: str | None
    amount: str | None


class Document(Record):
    document_type: Literal["рахунок", "видаткова накладна", "інший", "невідомо"]
    number: str | None
    date: str | None
    valid_until: str | None
    supplier: Supplier
    buyer: Party
    items: list[Line]
    total_without_vat: str | None
    vat: str | None
    total: str | None


def output_schema() -> dict:
    return Document.model_json_schema()


def validate(raw: str) -> dict:
    return Document.model_validate_json(raw).model_dump()
