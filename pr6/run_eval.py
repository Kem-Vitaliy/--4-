"""Прогін того самого набору з двома лімітами контексту."""
import json
from pathlib import Path
from time import sleep

from app import rag, retrieval

EVAL_DIR = Path(__file__).resolve().parent / "eval"


def run_question(case, search, limit):
    for attempt in range(3):
        try:
            return rag.answer(case["питання"], search, case.get("фільтр", {}), limit=limit)
        except rag.AnswerError as error:
            transient = error.status in {429, 503, 504} or str(error) == "Gemini не обробив запит."
            if attempt == 2 or not transient:
                return {**error.evidence, "error": str(error), "status": error.status}
            sleep(3 * (attempt + 1))


def main():
    questions = json.loads((EVAL_DIR / "questions.json").read_text(encoding="utf-8"))["питання"]
    search = rag.initialize()
    runs = []
    for limit in (retrieval.CONTEXT_TOP_K, retrieval.CONTEXT_TOP_K + 2):
        results = []
        runs.append({"limit": limit, "rows": results})
        for number, case in enumerate(questions, 1):
            response = run_question(case, search, limit)
            context = {item["source"] for item in response.get("retrieved", [])}
            results.append({
                "id": number, "case": case, "response": response,
                "expected_in_context": sorted(context.intersection(case["очікувані_документи"])),
            })
            (EVAL_DIR / "results.json").write_text(json.dumps(runs, ensure_ascii=False, indent=2), encoding="utf-8")
            print(limit, number, response.get("error", response.get("found")), flush=True)


if __name__ == "__main__":
    main()
