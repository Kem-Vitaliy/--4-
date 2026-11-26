"""Сторінка і API розбору рахунків."""
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from . import extraction, images, llm

app = FastAPI(title="Розбір рахунків — ПР7")
INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"
SAMPLES = Path(__file__).resolve().parents[1] / "samples"
GROUPS = ("clean", "degraded")
for group in GROUPS:
    app.mount(f"/samples/{group}", StaticFiles(directory=SAMPLES / group), name=group)


@app.get("/", response_class=HTMLResponse)
def page():
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/samples")
def api_samples():
    return {group: sorted(file.name for file in (SAMPLES / group).iterdir()
                          if file.is_file() and file.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"})
            for group in GROUPS}


@app.post("/api/extract")
async def api_extract(image: UploadFile = File(...)):
    try:
        content = await image.read(images.UPLOAD_MAX_BYTES + 1)
        return asdict(await run_in_threadpool(extraction.process, content))
    except (images.ImageError, llm.LLMError) as error:
        raise HTTPException(error.status, str(error)) from error
    finally:
        await image.close()
