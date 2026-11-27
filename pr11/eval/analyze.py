"""Звіт зі структурованого журналу ПР11."""
import argparse
from collections import Counter, defaultdict
import json
from math import ceil
from pathlib import Path
from statistics import median


def read(path, since):
    return [row for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
            and (row := json.loads(line))["ts"] >= since]


def analyze(records):
    attempts = [r for r in records if r["event"] == "llm.attempt"]
    durations = sorted(r["elapsed"] for r in attempts)
    failed = [r for r in attempts if r["status"] != "ok"]
    spend = defaultdict(lambda: {"attempts":0,"cost":0.0,"tokens_in":0,"tokens_out":0})
    for r in attempts:
        bucket = spend[r["ts"][:10] + " " + r["model"]]
        bucket["attempts"] += 1
        bucket["cost"] += r["cost"]
        bucket["tokens_in"] += r["usage"]["prompt_tokens"]
        bucket["tokens_out"] += r["usage"]["completion_tokens"]
    for bucket in spend.values():
        bucket["cost"] = round(bucket["cost"],9)
    events = Counter(r["event"] for r in records)
    by_key = Counter(r["cache_key"] for r in attempts)
    by_draft = Counter(r["draft_id"] for r in attempts)
    finishes = [r for r in records if r["event"] == "draft.finished"]
    hits, misses = events["cache.hit"], events["cache.miss"]
    return {
        "summary": {"records":len(records),"events":dict(events),"attempts":len(attempts),
                    "drafts":len(finishes),"states":dict(Counter(r["status"] for r in finishes))},
        "slow": {"p50":median(durations) if durations else None,
                 "p95":durations[ceil(.95*len(durations))-1] if durations else None,
                 "top": [{k:r.get(k) for k in ("request_id","draft_id","model","elapsed","queued","first_token")}
                         for r in sorted(attempts,key=lambda r:r["elapsed"],reverse=True)[:5]]},
        "failed": {"kinds":dict(Counter(r["kind"] for r in failed)),
                   "cost":round(sum(r["cost"] for r in failed),9),
                   "rescued_by_retry":sum(r["status"]=="done" and r["attempts"]>1 for r in finishes)},
        "repeated": {"keys":{k:n for k,n in by_key.items() if n>1},
                     "drafts":{k:n for k,n in by_draft.items() if n>1}},
        "spend": {"day_model":dict(spend),"estimated":sum(r["cost_estimated"] for r in attempts),
                  "total":round(sum(r["cost"] for r in attempts),9),
                  "fallback":round(sum(r["cost"] for r in attempts if r["fallback"]),9)},
        "cache": {"hits":hits,"misses":misses,"bypassed":events["cache.bypass"],
                  "hit_rate":hits/(hits+misses) if hits+misses else None},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log",nargs="?",default="logs/app.jsonl",type=Path)
    p.add_argument("--since",default="")
    p.add_argument("--request-id")
    p.add_argument("--section",choices=("all","summary","slow","failed","repeated","spend","cache"),default="all")
    args=p.parse_args()
    rows=read(args.log,args.since)
    if args.request_id:
        print(json.dumps([r for r in rows if r.get("request_id")==args.request_id],ensure_ascii=False,indent=2))
    else:
        result=analyze(rows)
        print(json.dumps(result if args.section=="all" else result[args.section],ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
