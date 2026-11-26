"""Схеми інструментів, перевірка доступу й вузькі результати."""
from dataclasses import dataclass
from decimal import Decimal
import re
from threading import Lock, RLock
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from shop import service

Text = Annotated[str, Field(min_length=1, max_length=100)]
Sku = Annotated[str, Field(pattern=r"^[A-Z0-9]{2,12}(?:-[A-Z0-9]{1,12})+$")]
Quantity = Annotated[int, Field(ge=1, le=50)]


class Arguments(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class Order(Arguments):
    order_id: Annotated[str, Field(pattern=r"^(?:№\s*)?[0-9](?:[0-9 \u00a0\u202f]{0,14}[0-9])?$")]


class Product(Arguments):
    sku: Sku


class Search(Arguments):
    query: Text
    category: Text | None = None
    max_price: Annotated[str, Field(pattern=r"^[0-9]{1,8}(?:\.[0-9]{1,2})?$")] | None = None


class Item(Product):
    quantity: Quantity


class Delivery(Arguments):
    city: Text
    method: Literal["branch", "courier", "pickup"]
    items: Annotated[list[Item], Field(min_length=1, max_length=10)]


class Return(Order, Product):
    reason: Literal["not_suitable", "defect", "wrong_item", "damaged"]
    quantity: Quantity


@dataclass
class Context:
    customer: str
    proposal: dict | None = None


class Denied(service.ShopError):
    code = "forbidden"


class Conflict(service.ShopError):
    code = "conflict"


def project(record, *fields):
    return {key: record[key] for key in fields if key in record}


def order_id(value):
    return re.sub(r"[^0-9]", "", value)


def owned(value, customer):
    record = service.get_order(order_id(value))
    if record["customer_id"] != customer:
        raise Denied("Це замовлення не належить поточному клієнтові.")
    return record


def list_orders(context, args):
    return [project(record, "order_id", "created_at", "status_label", "total") | {"units_count": record["items_count"]}
            for record in service.list_orders(context.customer)]


def get_order(context, args):
    record = owned(args.order_id, context.customer)
    return {**project(record, "order_id", "created_at", "status_label", "total"),
            "items": [project(item, "sku", "name", "quantity", "price") for item in record["items"]],
            "delivery": project(record["delivery"], "method", "carrier", "tracking", "delivered_at")}


def search_products(context, args):
    query = args.query.strip()
    sku = query.upper()
    if re.fullmatch(r"[A-Z0-9]{2,12}(?:-[A-Z0-9]{1,12})+", sku):
        try:
            record = service.get_product(sku)
        except service.NotFound:
            pass
        else:
            if args.category and record["category"].casefold() != args.category.casefold():
                return []
            if args.max_price and Decimal(record["price"]) > Decimal(args.max_price):
                return []
            return [project(record, "sku", "name", "category", "price")]
    return service.search_products(query, args.category, args.max_price, limit=5)


def get_product(context, args):
    record = service.get_product(args.sku)
    safe = project(record, "sku", "name", "category", "price", "weight_kg", "warranty_months", "returnable")
    safe["description"] = record["description"].split("Опис надано постачальником.", 1)[0].strip()
    return safe


def get_stock(context, args):
    return service.get_stock(args.sku)


def delivery_quote(context, args):
    return service.delivery_quote(args.city, args.method, [item.model_dump() for item in args.items])


def create_return(context, args):
    record = owned(args.order_id, context.customer)
    item = next((item for item in record["items"] if item["sku"] == args.sku), None)
    if item is None or args.quantity > item["quantity"]:
        raise service.InvalidRequest("Товару або такої кількості немає в замовленні.")
    proposal = {**args.model_dump(), "order_id": record["order_id"], "product": item["name"]}
    if context.proposal is not None and context.proposal != proposal:
        raise Conflict("За одне питання можна підготувати одну заявку.")
    context.proposal = proposal
    return {"state": "confirmation_required", **proposal, "reason_label": service.RETURN_REASONS[args.reason]}


# Застосунок серіалізує перевірку повторів разом зі створенням заявки.
_return_lock = Lock()
service_lock = RLock()
_completed: dict[tuple[str, str], dict] = {}


def reset_demo():
    with _return_lock:
        service.reset()
        _completed.clear()


def confirm(context, proposal):
    data = Return.model_validate(project(proposal, "order_id", "sku", "quantity", "reason"))
    key = (data.order_id, data.sku)
    with _return_lock:
        previous = _completed.get(key)
        if previous:
            if previous["customer"] == context.customer and previous["args"] == data:
                return previous["receipt"]
            raise Conflict("Для цієї позиції вже є заявка. Зверніться до оператора.")
        owned(data.order_id, context.customer)
        receipt = project(service.create_return(**data.model_dump()), "return_id", "order_id",
                          "sku", "quantity", "reason", "status", "next_steps")
        _completed[key] = {"customer": context.customer, "args": data, "receipt": receipt}
        return receipt


REGISTRY = {
    "list_orders": (Arguments, "Покажи всі замовлення поточного клієнта, якщо він не назвав номер.", list_orders),
    "get_order": (Order, "Деталі конкретного замовлення за номером; повертає статус, ТТН і позиції.", get_order),
    "search_products": (Search, "Знайди товар за короткою назвою, щоб отримати його артикул SKU.", search_products),
    "get_product": (Product, "Публічна картка товару за точним SKU з каталогу.", get_product),
    "get_stock": (Product, "Перевір доступну кількість і дату поставки за SKU.", get_stock),
    "delivery_quote": (Delivery, "Розрахуй доставку; зазнач місто у називному відмінку, спосіб і SKU товарів.", delivery_quote),
    "create_return": (Return, "Лише підготуй чернетку повернення. Потрібні номер, SKU позиції, кількість і названа причина. Нічого не створює до підтвердження клієнтом.", create_return),
}


def specs():
    return [{"type": "function", "function": {
        "name": name, "description": description, "parameters": model.model_json_schema(),
    }} for name, (model, description, _) in REGISTRY.items()]


def dispatch(name, raw, context):
    entry = REGISTRY.get(name)
    if entry is None:
        return "denied", {"ok": False, "code": "unknown_tool", "message": "Інструмент недоступний."}
    model, _, handler = entry
    try:
        args = model.model_validate_json(raw)
    except ValidationError:
        return "invalid", {"ok": False, "code": "invalid_arguments", "message": "Аргументи не відповідають JSON Schema."}
    try:
        with service_lock:
            data = handler(context, args)
    except service.ShopError as error:
        status = "unavailable" if error.code == "unavailable" else "denied"
        return status, {"ok": False, "code": error.code, "message": str(error)}
    return ("pending" if name == "create_return" else "ok"), {"ok": True, "data": data}
