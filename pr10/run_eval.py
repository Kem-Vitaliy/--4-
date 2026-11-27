"""Контрольні прогони шлюзу й HTTP без зовнішнього API."""
import asyncio
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
from time import monotonic
from unittest.mock import patch

from app import drafting, gateway, jobs, limits, samples
from app.main import app
from app.providers.base import Chunk, ProviderError

SAMPLE = samples.get("d01")
BASE = gateway.Settings(timeout=.35, idle_timeout=.13, total_timeout=1, max_attempts=3,
                        backoff_base=.015, backoff_max=.08, max_concurrent=2)


async def scenario(label, config=None, expected="done", failure=None, verify=None, **env):
    settings = config or BASE
    values = {"MOCK_FIRST_DELAY_MS":"15", "MOCK_DELAY_MS":"3", "MOCK_FAILURE_RATE":"0",
              "MOCK_FAIL_FIRST":"0", "MOCK_FAILURE_KIND":"unavailable", "MOCK_RETRY_AFTER":".08",
              "LLM_API_KEY":""} | {key: str(value) for key, value in env.items()}
    with patch.dict(os.environ, values), patch.object(gateway, "default", gateway.Gateway(settings)):
        draft = jobs.start(SAMPLE, "test")
        await jobs._tasks[draft.draft_id]
        assert draft.status == expected, (label, draft.error)
        if failure:
            assert draft.error["kind"] == failure, (label, draft.error)
        if verify:
            verify(draft)
    return {"name":label,"settings":asdict(settings),"mock":{k:v for k,v in values.items() if k.startswith("MOCK_")},
            "draft": jobs.snapshot(draft), "events": draft.events}


def pauses(draft):
    return [x["data"]["retry_in"] for x in draft.events
            if x["data"].get("status") == "queued" and "retry_in" in x["data"]]


async def http(method, path, payload=None, last_id=0):
    output=[]
    connected=True

    async def receive():
        nonlocal connected
        if connected:
            connected=False
            return {"type":"http.request","body":json.dumps(payload).encode() if payload else b"", "more_body":False}
        await asyncio.Future()

    async def send(event):
        output.append(event)

    headers=[(b"content-type",b"application/json"),(b"last-event-id",str(last_id).encode())]
    request={"type":"http","asgi":{"version":"3.0","spec_version":"2.4"},"http_version":"1.1",
             "method":method,"scheme":"http","path":path,"raw_path":path.encode(),"query_string":b"",
             "root_path":"","headers":headers,"client":("127.0.0.2",10001),"server":("127.0.0.1",8000)}
    await asyncio.wait_for(app(request,receive,send), 4)
    start=output[0]
    return start["status"], dict(start["headers"]), b"".join(row.get("body",b"") for row in output[1:])


async def main():
    rows=[]
    rows.append(await scenario("normal"))
    rows.append(await scenario("attempt_timeout", replace(BASE,timeout=.05,max_attempts=2),
        "failed","attempt_timeout",MOCK_FIRST_DELAY_MS=200))
    rows.append(await scenario("idle_timeout",replace(BASE,idle_timeout=.035,max_attempts=1),
        "failed","idle_timeout",MOCK_DELAY_MS=120))
    def rescued(d):
        assert d.attempts == 2 and len(pauses(d)) == 1
    rows.append(await scenario("retry_success",verify=rescued,MOCK_FAIL_FIRST=1))
    def exhausted(d):
        assert d.attempts == 3 and len(pauses(d)) == 2
    rows.append(await scenario("exhausted",expected="failed",failure="unavailable",
        verify=exhausted,MOCK_FAILURE_RATE=1))
    def fallback(d):
        assert d.fallback and d.attempts == 4
    rows.append(await scenario("fallback",replace(BASE,fallback="mock"),verify=fallback,MOCK_FAILURE_RATE=1))
    def permanent(d):
        assert d.attempts==1 and not pauses(d)
    for kind in ("auth","bad_request"):
        rows.append(await scenario("permanent_"+kind,expected="failed",failure=kind,
            verify=permanent,MOCK_FAILURE_RATE=1,MOCK_FAILURE_KIND=kind))
    def retry_delay(d):
        assert pauses(d)[0] >= .08
    rows.append(await scenario("provider_429",verify=retry_delay,MOCK_FAIL_FIRST=1,MOCK_FAILURE_KIND="rate_limit"))
    rows.append(await scenario("retry_after_over_budget",expected="failed",failure="rate_limit",
        verify=permanent,MOCK_FAILURE_RATE=1,MOCK_FAILURE_KIND="rate_limit",MOCK_RETRY_AFTER=90))
    def renewed(d):
        assert d.text==SAMPLE["reply_example"] and d.attempts==2
        assert sum(e["data"].get("reset",False) for e in d.events)==2
    rows.append(await scenario("mid_stream",verify=renewed,MOCK_FAIL_FIRST=1,MOCK_FAILURE_KIND="mid_stream"))
    rows.append(await scenario("total_timeout",replace(BASE,total_timeout=.05),
        "failed","total_timeout",MOCK_FIRST_DELAY_MS=200))

    with (patch.dict(os.environ, {"MOCK_FIRST_DELAY_MS":"20","MOCK_DELAY_MS":"25","MOCK_FAILURE_RATE":"0"}),
         patch.object(gateway,"default",gateway.Gateway(replace(BASE,timeout=1,total_timeout=3)))):
        started=monotonic()
        status,_,payload=await http("POST","/api/drafts",{"request_id":"d01","client":"operator"})
        assert status==202 and monotonic()-started<.1
        draft=jobs.get(json.loads(payload)["draft_id"])
        async with asyncio.timeout(2):
            while not draft.text:
                if draft.status in jobs.TERMINAL:
                    raise AssertionError(draft.error)
                await asyncio.sleep(.005)
        previous=draft.text
        status,_,_=await http("POST",f"/api/drafts/{draft.draft_id}/cancel")
        assert status==200
        await asyncio.sleep(.04)
        assert draft.status=="cancelled" and draft.text==previous
        duplicate,_,_=await http("POST",f"/api/drafts/{draft.draft_id}/cancel")
        assert duplicate==409
        rows.append({"name":"cancel","draft":jobs.snapshot(draft),"events":draft.events})

        reload_draft=jobs.start(SAMPLE,"reload")
        source=jobs.subscribe(reload_draft.draft_id)
        first_event=await anext(source)
        assert first_event["id"]==1 and reload_draft.status in {"queued","running"}
        await source.aclose()
        replay=[event async for event in jobs.subscribe(reload_draft.draft_id,since=first_event["id"])]
        assert replay[-1]["event"]=="done" and all(event["id"]>1 for event in replay)
        rows.append({"name":"reload_while_running","draft":jobs.snapshot(reload_draft),
                     "events":reload_draft.events,"resume_from":first_event["id"]})

        times=[]
        burst=[jobs.start(SAMPLE,str(i)) for i in range(5)]
        await asyncio.gather(*(jobs._tasks[item.draft_id] for item in burst))
        for item in burst:
            times.extend([(jobs._started[item.draft_id]+item.elapsed["first_token"],1),
                          (jobs._started[item.draft_id]+item.elapsed["total"],-1)])
        active=peak=0
        for _,change in sorted(times):
            active+=change
            peak=max(peak,active)
        assert peak==2 and all(item.status=="done" for item in burst)
        rows.append({"name":"burst","peak":peak,"drafts":[jobs.snapshot(item) for item in burst]})
        finished=burst[0]
        status,_,_=await http("POST",f"/api/drafts/{finished.draft_id}/cancel")
        assert status==409
        rows.append({"name":"cancel_done","http":status})
        path=f"/api/drafts/{finished.draft_id}/events"
        status,headers,body=await http("GET",path)
        assert status==200 and headers[b"content-type"].startswith(b"text/event-stream") and b"event: done" in body
        status,_,tail=await http("GET",path,last_id=2)
        assert b"id: 1\n" not in tail and b"id: 2\n" not in tail and b"event: done" in tail
        rows.append({"name":"reconnect","events":finished.events,"draft":jobs.snapshot(finished),"resume_from":2})
        with patch.object(limits,"PER_MINUTE",2),patch.dict(limits._clients,clear=True):
            statuses=[]
            for i in range(5):
                status,headers,payload=await http("POST","/api/drafts",{"request_id":"d01","client":str(i)})
                statuses.append(status)
            assert statuses==[202,202,429,429,429] and int(headers[b"retry-after"])>0
            assert json.loads(payload)["error"]["request_id"]
            rows.append({"name":"client_rate_limit","statuses":statuses,
                         "retry_after":int(headers[b"retry-after"])})
        await jobs.shutdown()
    with (patch.dict(os.environ, {"MOCK_FAIL_FIRST":"3","MOCK_FAILURE_KIND":"rate_limit",
                                  "MOCK_RETRY_AFTER":".6","MOCK_FIRST_DELAY_MS":"10"}),
          patch.object(gateway,"default",gateway.Gateway(BASE))):
        draft=jobs.start(SAMPLE,"cancel-backoff")
        task=jobs._tasks[draft.draft_id]
        async with asyncio.timeout(1):
            while not pauses(draft):
                if draft.status in jobs.TERMINAL:
                    raise AssertionError(draft.error)
                await asyncio.sleep(.005)
        jobs.cancel(draft.draft_id)
        await asyncio.gather(task,return_exceptions=True)
        assert draft.status=="cancelled" and draft.attempts==1
        rows.append({"name":"cancel_backoff","draft":jobs.snapshot(draft),"events":draft.events})
    rows.append(await scenario("no_key"))
    Path("eval/results.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf-8")
    for row in rows:
        print(row["name"],row.get("draft",{}).get("status","passed"))


if __name__ == "__main__":
    asyncio.run(main())
