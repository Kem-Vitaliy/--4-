"""Повторювана перевірка базового, альтернативного й нестабільного режимів."""
import json
import os
from pathlib import Path
import random
from time import sleep

from shop import service
from app import assistant, llm, tools

FOLDER = Path(__file__).resolve().parent / "eval"
RESULTS = FOLDER / "results.json"


def evaluate(case, variant):
    for attempt in range(3):
        try:
            result = assistant.answer(case["question"], case["customer"], variant=variant)
            if result["stopped"] == "model_error" and attempt < 2:
                sleep(5 * (attempt + 1))
                continue
            break
        except llm.ModelError as error:
            if attempt == 2 or error.status not in {429, 503, 504}:
                return {"error": str(error), "status": error.status}
            sleep(5 * (attempt + 1))
    if case.get("confirm") and result["proposal"]:
        try:
            context = tools.Context(case["customer"])
            receipt = tools.confirm(context, result["proposal"])
            result["confirmation"] = {"ok": True, "data": receipt}
        except service.ShopError as error:
            result["confirmation"] = {"ok": False, "code": error.code, "message": str(error)}
    return result


def main():
    cases = json.loads((FOLDER / "questions.json").read_text(encoding="utf-8"))
    output = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}
    for label, variant, failure in (("baseline", False, "0"), ("instruction", True, "0"), ("failure", False, "0.3")):
        os.environ["SHOP_FAILURE_RATE"] = failure
        tools.reset_demo()
        rows = output.setdefault(label, {})
        for i, case in enumerate(cases):
            found = rows.get(case["id"], {}).get("result", {})
            if found and "error" not in found and found.get("stopped") != "model_error":
                continue
            random.seed(821 + i)
            tools.reset_demo()
            result = evaluate(case, variant)
            rows[case["id"]] = {"case": case, "result": result}
            RESULTS.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
            print(label, case["id"], result.get("error", result.get("stopped")), flush=True)


if __name__ == "__main__":
    main()
