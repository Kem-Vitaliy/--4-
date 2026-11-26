"""Послідовний прогін трьох конфігурацій на однакових зверненнях."""
import json
from pathlib import Path

from app import llm
from app.schema import validate

HERE = Path(__file__).resolve().parent
COMPARE = HERE / "compare"


def run() -> None:
    cases = json.loads((COMPARE / "requests.json").read_text(encoding="utf-8"))
    context = (HERE / "context.md").read_text(encoding="utf-8")
    scenarios = [[item["текст"]] for item in cases["звернення"]]
    scenarios.extend(item["репліки"] for item in cases["діалоги"])
    output = COMPARE / "results.json"
    rows = []

    for mode in ("vague", "prompt", "context"):
        for case, turns in enumerate(scenarios, start=1):
            history = []
            for turn, text in enumerate(turns, start=1):
                row = {"mode": mode, "case": case, "turn": turn, "message": text}
                try:
                    if mode == "context":
                        messages = llm.build_messages(text, history, context)
                    else:
                        instruction = llm.SYSTEM if mode == "prompt" else "Відповідай як помічник інтернет-магазину."
                        messages = [
                            {"role": "system", "content": instruction},
                            {"role": "user", "content": text},
                        ]
                    row.update(llm.complete(messages, structured=mode == "context"))
                    try:
                        row["result"] = validate(row["raw"])
                        row["schema_valid"] = True
                    except ValueError:
                        row["schema_valid"] = False

                    if mode == "context":
                        try:
                            result = llm.validate_reply(row["raw"], messages)
                        except ValueError:
                            row["accepted"] = False
                        else:
                            row.update(accepted=True, result=result)
                            history.extend([
                                {"role": "user", "content": text},
                                {"role": "assistant", "content": result["reply"]},
                            ])
                except llm.LLMError as error:
                    row.update(error=str(error), status=error.status)
                rows.append(row)
                output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
                print(mode, case, turn, row.get("error", row.get("schema_valid")), flush=True)
                if row.get("status") in {429, 503}:
                    raise SystemExit("Прогін зупинено. Часткові результати збережено.")


if __name__ == "__main__":
    run()
