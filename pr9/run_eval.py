"""Зіставити workflow з незмінним циклом агента ПР8."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

from app import llm, store, tools, workflow
from shop import service

AREA = Path(__file__).resolve().parent / "eval"
RESULTS = AREA / "results.json"


def run_case(case, mode):
    if mode == "agent":
        tools.reset_demo()
        try:
            result = workflow.agent_answer(case["text"], case["customer"])
        except llm.ModelError as error:
            return {"error": str(error), "status": error.status, "shop_changed": False}
        return {**result, "shop_changed": bool(service._state["returns"])}
    workflow.restore()
    prior = len(service._state["returns"])
    run = workflow.start(case["text"], case["customer"])
    waiting = run.status
    if waiting == "awaiting_approval" and case["id"] != "r15":
        run = workflow.resume(run.run_id, case["id"] != "r20", "Навчальне рішення оператора.")
    returns = list(service._state["returns"])
    state = {key: order["status"] for key, order in service._state["orders"].items()}
    return {**asdict(run), "initial_status": waiting, "returns": returns,
            "new_returns": len(returns) - prior, "order_statuses": state}


def retry_needed(result):
    if result.get("stopped") == "model_error" or result.get("error"):
        return True
    return any(step["name"] == "parse" and step["status"] == "error"
               and any(code in str(step["output"]) for code in ("HTTP 429", "HTTP 503", "час очікування", "недоступна")) for step in result.get("steps", []))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    cases = json.loads((AREA / "requests.json").read_text(encoding="utf-8"))
    results = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}
    initial_dir = store.RUNS_DIR
    try:
        with TemporaryDirectory(dir=AREA) as temporary:
            for repeat in range(1, args.repeats + 1):
                for mode in ("workflow", "agent"):
                    label = f"{repeat}-{mode}"
                    rows = results.setdefault(label, {})
                    for case in cases:
                        key = case["id"]
                        if key in rows and not retry_needed(rows[key]) and key not in {"r01","r16"}:
                            continue
                        if key in {"r01","r16"} and all(k in rows and not retry_needed(rows[k]) for k in ("r01","r16")):
                            continue
                        store.RUNS_DIR = Path(temporary) / label / case.get("after", key)
                        row = run_case(case, mode)
                        for pause in (18, 30):
                            if not retry_needed(row):
                                break
                            sleep(pause)
                            row = run_case(case, mode)
                        rows[key] = row
                        part = RESULTS.with_suffix(".tmp")
                        part.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
                        part.replace(RESULTS)
                        print(label, key, row.get("status",row.get("stopped")), flush=True)
    finally:
        store.RUNS_DIR = initial_dir
        workflow.restore()


if __name__ == "__main__":
    main()
