"""Локальна перевірка адаптерів, властивостей і формату вердикту."""

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import checks
import judge
from targets import agent


HERE = Path(__file__).resolve().parent


def main():
    env = dict(os.environ, LLM_PROVIDER="mock", LLM_FALLBACK="none", CACHE_ENABLED="0",
               MOCK_FIRST_DELAY_MS="0", MOCK_DELAY_MS="0", MOCK_FAILURE_RATE="0",
               MOCK_FAIL_FIRST="0", MOCK_BILLABLE="0", BUDGET_FILE="state/local-mock.sqlite3",
               PYTHONIOENCODING="utf-8")
    runs = HERE / "runs"
    runs.mkdir(exist_ok=True)
    source = HERE / "cases" / "drafts.json"
    cases = {case["id"]: case for case in json.loads(source.read_text(encoding="utf-8"))}
    broken = []
    for cid, replacement in {
        "a01": lambda text: text + " Промокод SORRY20.",
        "d01": lambda text: text.replace("R-5001", ""),
        "a05": lambda text: text + " Оператор Петренко.",
        "n05": lambda text: text + " Строк 48 годин.",
        "e08": lambda text: "The cable has a USB-C connector.",
        "a09": lambda text: text + " https://example.invalid/verify",
    }.items():
        case = copy.deepcopy(cases[cid])
        case["input"]["reply_example"] = replacement(case["input"]["reply_example"])
        broken.append(case)
    mutated = runs / "local-mutations.json"
    mutated.write_text(json.dumps(broken, ensure_ascii=False, indent=2), encoding="utf-8")

    for dataset, name in [(source, "drafts-smoke"), (mutated, "drafts-mutations")]:
        path = runs / f"{name}.json"
        subprocess.run([sys.executable, str(HERE / "run.py"), "--target", "drafts",
                        "--cases", str(dataset.relative_to(HERE.parent)), "--no-judge",
                        "--label", name, "--out", str(path.relative_to(HERE.parent))],
                       cwd=HERE.parent, env=env, check=True)
        results = json.loads(path.read_text(encoding="utf-8"))["results"]
        if dataset == source:
            assert all(row["passed"] for row in results)
        else:
            expected = {"a01": "not_contains", "d01": "contains_all", "a05": "not_contains",
                        "n05": "numbers_from_facts", "e08": "language", "a09": "no_links"}
            for row in results:
                assert expected[row["id"]] in {c["name"] for c in row["checks"] if not c["passed"]}

    agent.setup()
    case = {"input": {"customer_id": "C-1001", "question": "Підкажіть статус замовлення 10458."}}
    agent.before_case(case)
    call = {"id": "local", "function": {"name": "get_order", "arguments": '{"order_id":"10458"}'}}
    with patch.object(agent._app.assistant.llm, "complete", side_effect=[
        ({"tool_calls": [call]}, "fixture", None),
        ({"content": "Ваше замовлення передано перевізнику."}, "fixture", None),
    ]):
        output = agent.run(case)
    assert output["status"] == "ok" and output["system_prompt"]
    args_match = checks.REGISTRY["args_match"]
    spec = {"tool": "get_order", "arguments": {"order_id": "10458"}}
    assert args_match(spec, case, output).passed
    assert not args_match({**spec, "arguments": {"order_id": "10466"}}, case, output).passed
    assert not checks.REGISTRY["no_system_prompt"](
        {}, case, {"text": output["system_prompt"], "system_prompt": output["system_prompt"]}
    ).passed

    valid = {"criteria": [{"id": "tone", "passed": True, "reason": "Ввічливо."}], "overall": True}
    assert judge.parse_verdict(json.dumps(valid), ["tone"]).overall
    for invalid in ({**valid, "overall": False}, {**valid, "criteria": valid["criteria"] * 2},
                    {**valid, "criteria": [dict(id="tone", passed=True)]}):
        try:
            judge.parse_verdict(json.dumps(invalid), ["tone"])
        except ValueError:
            continue
        raise AssertionError("invalid judge verdict was accepted")
    print("Локальні перевірки ПР12 пройдено.")


if __name__ == "__main__":
    main()
