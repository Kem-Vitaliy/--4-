"""Порівняння двох методів до й після зміни розміру фрагмента."""
import json
from pathlib import Path
from time import perf_counter

from app import documents, embeddings, index, keyword

COMPARE = Path(__file__).resolve().parent / "compare"
ALTERNATE_SIZE = 850


def evaluate(stored, queries, query_vectors):
    position = index.matching(stored.chunks, {"audience": "клієнти"})
    public = index.build([stored.chunks[i] for i in position], stored.vectors[position], stored.model_name)
    lexical = keyword.build(public.chunks)
    rows = []
    for number, (case, (vector, encoding_seconds)) in enumerate(zip(queries, query_vectors), 1):
        query = case["запит"]
        expected = case["очікуваний_документ"]
        filters = {"status": "чинний", **case.get("фільтр", {})}
        row = {"id": number, "query": query, "kind": case["вид"], "expected": expected,
               "embedding_seconds": encoding_seconds, "filters": filters}
        for mode in ("semantic", "keyword"):
            started = perf_counter()
            if mode == "semantic":
                hits = index.search(public, vector, len(public), filters, None)
            else:
                hits = keyword.search(lexical, query, len(public), filters)
            ranking_seconds = perf_counter() - started
            position = next((i for i, hit in enumerate(hits, 1) if hit.chunk.source == expected), None)
            row[mode] = {
                "rank": position,
                "top_score": hits[0].score if hits else None,
                "expected_score": hits[position - 1].score if position else None,
                "above": list(dict.fromkeys(hit.chunk.source for hit in hits[:position - 1])) if position else [],
                "top3": [{"source": hit.chunk.source, "section": hit.chunk.metadata["section"],
                          "score": hit.score} for hit in hits[:3]],
                "seconds": ranking_seconds + (encoding_seconds if mode == "semantic" else 0),
            }
        rows.append(row)
    return rows


def main():
    raw = json.loads((COMPARE / "queries.json").read_text(encoding="utf-8"))
    queries = raw["запити"]
    baseline = index.load()
    if baseline.model_name != embeddings.MODEL_NAME or baseline.vectors.shape[1] != embeddings.DIMENSIONS:
        raise ValueError("Перебудуйте індекс поточними параметрами моделі.")
    query_vectors = []
    for i, case in enumerate(queries, 1):
        started = perf_counter()
        vector = embeddings.embed_query(case["запит"])
        query_vectors.append((vector, perf_counter() - started))
        print(f"Запит {i}/{len(queries)}", flush=True)
    base_size = documents.CHUNK_SIZE
    base_results = evaluate(baseline, queries, query_vectors)
    documents.CHUNK_SIZE = ALTERNATE_SIZE
    chunks = documents.load_chunks()
    documents.CHUNK_SIZE = base_size
    known = {chunk.text: vector for chunk, vector in zip(baseline.chunks, baseline.vectors)}
    pending = list(dict.fromkeys(chunk.text for chunk in chunks if chunk.text not in known))
    known.update(zip(pending, embeddings.embed_passages(pending)))
    alternate = index.build(chunks, [known[chunk.text] for chunk in chunks], embeddings.MODEL_NAME)
    delivery_query = queries[7]["запит"]
    delivery_vector = query_vectors[7][0]
    scope = {"audience": "клієнти"}
    audits = {
        "delivery_without_status": {
            "semantic": [hit.chunk.source for hit in index.search(baseline, delivery_vector, 3, scope, None)],
            "keyword": [hit.chunk.source for hit in keyword.search(keyword.build(baseline.chunks), delivery_query, 3, scope)],
        },
        "internal_only_audit": {
            "semantic": [hit.chunk.source for hit in index.search(baseline, query_vectors[8][0], 3, threshold=None)],
            "keyword": [hit.chunk.source for hit in keyword.search(keyword.build(baseline.chunks), queries[8]["запит"], 3)],
        },
    }
    result = {"model": embeddings.MODEL_NAME, "audit": audits, "runs": [
        {"chunk_size": base_size, "chunks": len(baseline), "rows": base_results},
        {"chunk_size": ALTERNATE_SIZE, "chunks": len(alternate), "rows": evaluate(alternate, queries, query_vectors)},
    ]}
    (COMPARE / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Результати збережено у compare/results.json")


if __name__ == "__main__":
    main()
