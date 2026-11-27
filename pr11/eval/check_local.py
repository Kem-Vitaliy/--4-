"""Відтворювані HTTP-перевірки ПР11 з локальним провайдером."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep

from replay import api, make_sequence, order, summarize
from analyze import analyze, read

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval/results"
BASE = "http://127.0.0.1:18092"


@contextmanager
def server(label, budget_path=None, cache_path=None, **overrides):
    environment = {
        **os.environ, "LLM_PROVIDER":"mock","LLM_API_KEY":"","LLM_FALLBACK":"none",
        "LOG_FILE":str(OUT/f"{label}.jsonl"),"BUDGET_FILE":str(budget_path or OUT/f"{label}.sqlite3"),
        "CACHE_FILE":str(cache_path or OUT/f"{label}-cache.json"),
        "CACHE_ENABLED":"1","RATE_LIMIT_PER_MINUTE":"150","BUDGET_DAILY_USD":"1",
        "MOCK_FIRST_DELAY_MS":"20","MOCK_DELAY_MS":"2","MOCK_FAILURE_RATE":"0","MOCK_FAIL_FIRST":"0",
        "LLM_BACKOFF_BASE":".02","LLM_BACKOFF_MAX":".1",**{k:str(v) for k,v in overrides.items()},
    }
    with (OUT/f"{label}.console").open("wb") as console:
        process = subprocess.Popen([sys.executable,"-m","uvicorn","app.main:app",
            "--host","127.0.0.1","--port","18092"],cwd=ROOT,env=environment,stdout=console,stderr=console)
        try:
            until = monotonic()+12
            while monotonic()<until:
                if process.poll() is not None:
                    raise RuntimeError(f"{label}: server exited")
                try:
                    if api(BASE,"GET","/api/health")[0]==200:
                        break
                except OSError:
                    sleep(.1)
            else:
                raise RuntimeError(f"{label}: no HTTP response")
            yield environment
        finally:
            process.terminate()
            process.wait(timeout=10)


def request(sample="d01",fresh=False):
    return order(BASE,sample,"evaluation",fresh,10)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    suffix = str(int(monotonic()*1000))
    result={}
    def tagged(label):
        return "mock-"+suffix+"-"+label
    for label, enabled in (("no-cache",0),("cache",1)):
        with server(tagged(label),CACHE_ENABLED=enabled):
            ids=[sample["id"] for sample in api(BASE,"GET","/api/requests")[1]]
            sequence=make_sequence(ids,20,1,.5)
            started=monotonic()
            rows=[request(rid) for rid in sequence]
            result[label]={"summary":summarize(rows),"runtime":monotonic()-started,"sequence":sequence}
    assert result["no-cache"]["summary"]["provider_attempts"]==20
    assert result["cache"]["summary"]["cached_hits"]>0
    with server(tagged("burst"),MOCK_FIRST_DELAY_MS=140):
        with ThreadPoolExecutor(max_workers=5) as pool:
            burst=list(pool.map(lambda _:request(),range(5)))
        assert summarize(burst)["provider_attempts"]==1
        assert summarize(burst)["cached_hits"]==4
        rerun=request(fresh=True)
        assert summarize([rerun])["provider_attempts"]==1
        assert summarize([request()])["cached_hits"]==1
        result["burst"]=summarize(burst)

    with server(tagged("ttl"),CACHE_TTL_SECONDS=1):
        assert summarize([request()])["provider_attempts"]==1
        assert summarize([request()])["cached_hits"]==1
        sleep(1.05)
        assert summarize([request()])["provider_attempts"]==1
    shared=OUT/(tagged("version")+".json")
    with server(tagged("v1"),cache_path=shared,PROMPT_VERSION="v1"):
        assert summarize([request()])["provider_attempts"]==1
    with server(tagged("v2"),cache_path=shared,PROMPT_VERSION="v2"):
        assert summarize([request()])["provider_attempts"]==1

    retry = tagged("retry")
    with server(retry,MOCK_FAIL_FIRST=2,MOCK_FAILURE_KIND="mid_stream",CACHE_ENABLED=0):
        status,draft,headers=api(BASE,"POST","/api/drafts",{"request_id":"d01","client":"Бондар"})
        assert status==202
        request_id=headers.get("X-Request-ID") or headers.get("x-request-id")
        until=monotonic()+5
        while monotonic()<until:
            d=api(BASE,"GET",f'/api/drafts/{draft["draft_id"]}')[1]
            if d["status"]=="done":
                break
            sleep(.05)
        assert d["attempts"]==3 and d["cost_estimated"] and d["cost"]>0
        status,error,headers=api(BASE,"POST","/api/drafts",{"request_id":"unknown"})
        assert status==404 and error["error"]["request_id"]==(headers.get("X-Request-ID") or headers.get("x-request-id"))
    retry_log=OUT/(retry+".jsonl")
    trace=[row for row in read(retry_log,"") if row.get("request_id")==request_id]
    assert sum(r["event"]=="llm.attempt" for r in trace)==3 and any(r["event"]=="draft.finished" for r in trace)
    assert not any(value in retry_log.read_text(encoding="utf-8")
                   for value in ("Бондар","10412","Добрий день","AIza"))
    result["trace"]={"id":request_id,"draft":draft["draft_id"],"events":trace}

    with server(tagged("transient-batch"),MOCK_FAIL_FIRST=1,MOCK_FAILURE_KIND="unavailable",CACHE_ENABLED=0):
        with ThreadPoolExecutor(max_workers=3) as pool:
            batch=list(pool.map(lambda _:request(fresh=True),range(15)))
        repeated=summarize(batch)
        assert repeated["statuses"]=={"done":15} and repeated["provider_attempts"]==30
        result["transient_batch"]=repeated
    with server(tagged("auth"),MOCK_FAILURE_RATE=1,MOCK_FAILURE_KIND="auth"):
        assert summarize([request()])["provider_attempts"]==1
    with server(tagged("slow"),MOCK_FIRST_DELAY_MS=850,LLM_MAX_CONCURRENT=1,CACHE_ENABLED=0):
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda _:request(fresh=True),range(3)))
    slow=read(OUT/(tagged("slow")+".jsonl"),"")
    assert max(r["queued"] for r in slow if r["event"]=="llm.attempt")>.5

    budget_path=OUT/(tagged("budget")+".sqlite3")
    disk_cache=OUT/(tagged("budget")+".json")
    common={"BUDGET_DAILY_USD":"0.0022","BUDGET_WARN_AT":"0.12","MOCK_FIRST_DELAY_MS":"250"}
    with server(tagged("budget"),budget_path,disk_cache,**common):
        with ThreadPoolExecutor(max_workers=2) as pool:
            pair=list(pool.map(lambda _:request(fresh=True),range(2)))
        stats=summarize(pair)
        assert stats["provider_attempts"]==1 and stats["statuses"].get("failed")==1,stats
        info=api(BASE,"GET","/api/usage")[1]["budget"]
        assert info["spent"]>0 and info["warning"]
        blocked=request(fresh=True)
        assert blocked["status"]=="failed" and blocked["error"]["kind"]=="budget" and blocked["error"]["reset_at"]
        assert summarize([request()])["cached_hits"]==1
    with server(tagged("budget-restart"),budget_path,disk_cache,**common):
        after=api(BASE,"GET","/api/usage")[1]["budget"]
        assert after["spent"]==info["spent"]
        assert summarize([request(fresh=True)])["statuses"].get("failed")==1
    result["budget"]={"after":after,"pair":stats}
    all_rows=[r for path in OUT.glob(f"mock-{suffix}-*.jsonl") for r in read(path,"")]
    result["report"]=analyze(all_rows)
    (OUT/"local.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print("PR11 local HTTP checks passed; logs",suffix,flush=True)


if __name__=="__main__":
    main()
