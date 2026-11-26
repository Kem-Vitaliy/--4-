"""Два прогони оцінювання, порівняння полів і контроль тихих помилок."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import re
from time import sleep
import unicodedata

from app import extraction, images, llm, rules

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "eval/results.json"
MONEY = {"quantity", "price", "amount", "vat", "total", "total_without_vat"}


def flatten(value, prefix=""):
    if isinstance(value, dict):
        for key, entry in value.items():
            yield from flatten(entry, f"{prefix}.{key}" if prefix else key)
    elif isinstance(value, list):
        for i, entry in enumerate(value):
            yield from flatten(entry, f"{prefix}.{i}")
    else:
        yield prefix, value


def normalized(field, value):
    if value is None or not str(value).strip():
        return None
    if field.rsplit(".", 1)[-1] in MONEY:
        parsed = rules.number(value)
        if parsed is not None:
            return parsed
    if field.endswith((".code", ".iban")):
        return rules.compact(str(value))
    if field == "number":
        return rules.compact(str(value)).translate(str.maketrans("–—‑АВЕКМНОРСТХІ", "---ABEKMHOPCTXI"))
    text = unicodedata.normalize("NFKC", str(value)).casefold().replace("ʼ", "")
    return " ".join(re.sub(r"[^\w\s-]", "", text).split())


def critical(field):
    return field == "document_type" or field in {
        "number", "date", "valid_until", "total_without_vat", "vat", "total",
    } or field.startswith(("supplier.", "buyer.")) or field.rsplit(".", 1)[-1] in MONEY


def rules_for(field, issues):
    related = {
        "arithmetic_line": lambda path: path.rpartition(".")[0] == field.rpartition(".")[0]
        and field.rsplit(".", 1)[-1] in {"quantity", "price", "amount"},
        "arithmetic_subtotal": lambda path: field.startswith("items.") and field.endswith(".amount"),
        "arithmetic_total": lambda path: field in {"total_without_vat", "vat", "total"},
        "arithmetic_vat": lambda path: field in {"total_without_vat", "vat"},
    }
    return sorted({issue["rule"] for issue in issues
                   if field == issue["field"] or field.startswith(issue["field"] + ".")
                   or (issue["rule"] in related and related[issue["rule"]](issue["field"]))})


def compare(expected, actual, issues):
    target, read = dict(flatten(expected)), dict(flatten(actual))
    result = []
    for field in sorted(target.keys() | read.keys()):
        wanted, observed = normalized(field, target.get(field)), normalized(field, read.get(field))
        label = ("correct" if wanted == observed else "omission" if observed is None
                 else "hallucination" if wanted is None else "error")
        result.append({"field": field, "status": label, "expected": target.get(field),
                       "actual": read.get(field), "critical": critical(field),
                       "caught_by": rules_for(field, issues) if label != "correct" else []})
    return result


def evaluate(case, content, side):
    for attempt in range(4):
        try:
            result = asdict(extraction.process(content, side))
            break
        except (images.ImageError, llm.LLMError) as error:
            retry = error.status in {429, 503, 504} or str(error) == "Gemini не зміг обробити зображення."
            if attempt == 3 or not retry:
                return {"error": str(error), "status": error.status}
            sleep(5 * (attempt + 1))
    return score(case, result)


def score(case, result):
    document = result["document"]
    issues = rules.check(document)
    result["issues"] = [asdict(issue) for issue in issues]
    result["decision"], result["reasons"] = extraction.decide(document, issues)
    result["fields"] = compare(case["fields"], document, result["issues"])
    result["silent_errors"] = [item["field"] for item in result["fields"]
                               if item["status"] != "correct" and result["decision"] == "auto"]
    return result


def main():
    parser = argparse.ArgumentParser(description="Оцінити вилучення даних.")
    parser.add_argument("--rescore", action="store_true", help="Перевірити збережені поля без Gemini.")
    args = parser.parse_args()
    cases = json.loads((ROOT / "samples/expected.json").read_text(encoding="utf-8"))
    own = ROOT / "eval/own_expected.json"
    if own.exists():
        cases.update(json.loads(own.read_text(encoding="utf-8")))
    runs = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}
    if args.rescore:
        if not runs:
            raise SystemExit("Немає збережених результатів.")
        for rows in runs.values():
            for name, row in rows.items():
                if "document" in row["result"]:
                    score(cases[name], row["result"])
        RESULTS.write_text(json.dumps(runs, ensure_ascii=False, indent=2), encoding="utf-8")
        return
    for side in (1600, 800):
        rows = runs.setdefault(str(side), {})
        for name, case in cases.items():
            if name in rows and "error" not in rows[name]["result"]:
                continue
            result = evaluate(case, (ROOT / "samples" / name).read_bytes(), side)
            rows[name] = {"variant": case["variant"], "expected_decision": case["expected_decision"],
                          "expected_checks": case["expected_checks"], "result": result}
            RESULTS.write_text(json.dumps(runs, ensure_ascii=False, indent=2), encoding="utf-8")
            print(side, name, result.get("decision", result.get("error")), flush=True)


if __name__ == "__main__":
    main()
