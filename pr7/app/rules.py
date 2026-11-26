"""Контроль реквізитів та арифметики вилученого рахунку."""
import json
import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache
from pathlib import Path

REFERENCE_DIR = Path(__file__).resolve().parents[1] / "reference"
CENT = Decimal("0.01")


@dataclass
class Issue:
    field: str
    rule: str
    message: str
    severity: str = "error"


@lru_cache(maxsize=1)
def load_reference() -> tuple[dict, dict]:
    company = json.loads((REFERENCE_DIR / "company.json").read_text(encoding="utf-8"))
    suppliers = json.loads((REFERENCE_DIR / "suppliers.json").read_text(encoding="utf-8"))
    return company, {supplier["code"]: supplier for supplier in suppliers}


def compact(value: str | None) -> str:
    return "".join((value or "").upper().split())


def name_key(value: str | None) -> str:
    return "".join(character for character in (value or "").casefold() if character.isalnum() and character != "ʼ")


def valid_code(code: str) -> bool:
    if not re.fullmatch(r"(?:[0-9]{8}|[0-9]{10})", code) or not int(code):
        return False
    digits = list(map(int, code))
    if len(digits) == 10:
        weights = (-1, 5, 7, 9, 4, 6, 10, 5, 7)
        return sum(d * w for d, w in zip(digits, weights)) % 11 % 10 == digits[-1]
    middle = 30_000_000 <= int(code) < 60_000_000
    first = (7, 1, 2, 3, 4, 5, 6) if middle else (1, 2, 3, 4, 5, 6, 7)
    second = (9, 3, 4, 5, 6, 7, 8) if middle else (3, 4, 5, 6, 7, 8, 9)
    control = sum(d * w for d, w in zip(digits, first)) % 11
    if control == 10:
        control = sum(d * w for d, w in zip(digits, second)) % 11 % 10
    return control == digits[-1]


def number(value) -> Decimal | None:
    text = compact(str(value)).replace(",", ".")
    if not re.fullmatch(r"[0-9]{1,12}(?:\.[0-9]{1,6})?", text):
        return None
    return Decimal(text)


def rounded(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def check(document: dict) -> list[Issue]:
    if document["document_type"] != "рахунок":
        return [Issue("document_type", "document_type", "Потрібен рахунок на оплату.")]
    issues = []

    def add(field, rule, message):
        issues.append(Issue(field, rule, message))

    def required(field, value):
        if value is None or not str(value).strip():
            add(field, "missing_required", "Обовʼязкове поле не прочитано.")
            return False
        return True

    def decimal(field, value, *, positive=False, money=True):
        if not required(field, value):
            return None
        amount = number(value)
        if amount is None or (positive and amount <= 0) or (money and amount != rounded(amount)):
            add(field, "amount_format", "Очікується коректне невідʼємне число.")
            return None
        return amount

    required("number", document["number"])
    dates = {}
    for field in ("date", "valid_until"):
        value = document[field]
        if field == "date" and not required(field, value):
            continue
        if value is None:
            continue
        try:
            if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
                raise ValueError
            dates[field] = date.fromisoformat(value)
        except ValueError:
            add(field, "date", "Некоректна календарна дата.")
    if dates.get("date") and dates.get("valid_until") and dates["valid_until"] < dates["date"]:
        add("valid_until", "date", "Строк дії раніше дати рахунку.")

    company, suppliers = load_reference()
    for party in ("supplier", "buyer"):
        values = document[party]
        required(f"{party}.name", values["name"])
        if required(f"{party}.code", values["code"]) and not valid_code(compact(values["code"])):
            add(f"{party}.code", "code_checksum", "Неправильний формат або контрольний розряд коду.")
    buyer = document["buyer"]
    for field, normalize in (("name", name_key), ("code", compact)):
        if buyer[field] and normalize(buyer[field]) != normalize(company[field]):
            add(f"buyer.{field}", "buyer", "Покупець не відповідає довіднику компанії.")

    supplier = document["supplier"]
    registered = suppliers.get(compact(supplier["code"]))
    if supplier["code"] and not registered:
        add("supplier.code", "supplier_registry", "Постачальника немає в довіднику.")
    if registered and supplier["name"] and name_key(supplier["name"]) != name_key(registered["name"]):
        add("supplier.name", "supplier_registry", "Назва не відповідає коду постачальника.")
    if required("supplier.iban", supplier["iban"]):
        iban = compact(supplier["iban"])
        if not re.fullmatch(r"UA[0-9]{27}", iban):
            add("supplier.iban", "iban_format", "Український IBAN має 29 символів, починається з UA.")
        elif iban[2:4] in {"00", "01", "99"} or int(iban[4:] + "3010" + iban[2:4]) % 97 != 1:
            add("supplier.iban", "iban_checksum", "IBAN не пройшов перевірку mod 97.")
        if registered and iban != compact(registered["iban"]):
            add("supplier.iban", "iban_registry", "IBAN не збігається з довідником постачальника.")

    amounts = []
    if not document["items"]:
        add("items", "missing_required", "Не прочитано жодної позиції.")
    for i, item in enumerate(document["items"]):
        prefix = f"items.{i}"
        required(f"{prefix}.name", item["name"])
        required(f"{prefix}.unit", item["unit"])
        quantity = decimal(f"{prefix}.quantity", item["quantity"], positive=True, money=False)
        price = decimal(f"{prefix}.price", item["price"], money=False)
        amount = decimal(f"{prefix}.amount", item["amount"])
        amounts.append(amount)
        if None not in (quantity, price, amount) and abs(rounded(quantity * price) - amount) >= CENT:
            add(f"{prefix}.amount", "arithmetic_line", "Сума не дорівнює кількості, помноженій на ціну.")
    subtotal, vat, total = (
        decimal(field, document[field]) for field in ("total_without_vat", "vat", "total")
    )
    if subtotal is not None and amounts and None not in amounts and subtotal != sum(amounts):
        add("total_without_vat", "arithmetic_subtotal", "Підсумок без ПДВ не дорівнює сумі позицій.")
    if None not in (subtotal, vat, total) and subtotal + vat != total:
        add("total", "arithmetic_total", "Усього не дорівнює підсумку без ПДВ плюс ПДВ.")
    if registered and None not in (subtotal, vat):
        expected = rounded(subtotal * Decimal("0.20")) if registered["vat_payer"] else Decimal(0)
        if expected != vat:
            add("vat", "arithmetic_vat", "ПДВ не відповідає ставці 20% або статусу постачальника.")
    return issues
