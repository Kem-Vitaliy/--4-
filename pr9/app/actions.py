"""Операції workflow, що не входять до реєстру моделі ПР8."""
from . import tools
from shop import service


def execution(action, customer, expected_status):
    args = action["arguments"]
    record = tools.owned(args["order_id"], customer)
    if record["status"] != expected_status:
        raise service.PolicyViolation("Статус замовлення змінився після перевірки.")
    if action["tool"] == "create_return":
        details = tools.Return.model_validate(args)
        raw = service.create_return(**details.model_dump())
        public = tools.project(raw, "return_id", "order_id", "sku", "quantity", "reason", "status", "next_steps")
        return {"tool": "create_return", "record": public, "created_at": raw["created_at"]}
    if action["tool"] == "cancel_order":
        raw = service.cancel_order(args["order_id"])
        public = tools.project(raw, "order_id", "status", "status_label")
        return {"tool": "cancel_order", "record": public}
    raise tools.Denied("Дію не дозволено.")


def project(effects):
    """Відновити зі SQLite проєкцію стану незмінного демосервісу."""
    service.reset()
    state = service._state
    for effect in effects:
        record = effect["record"]
        if effect["tool"] == "cancel_order":
            state["orders"][record["order_id"]]["status"] = record["status"]
        else:
            receipt = {**record, "created_at": effect["created_at"], "comment": ""}
            state["returns"][record["return_id"]] = receipt
            state["next_return"] = max(state["next_return"], int(record["return_id"][2:]) + 1)
