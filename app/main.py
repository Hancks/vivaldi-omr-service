"""omr-homr v1 — servizio OMR (foto/PDF di spartito → MusicXML) per il backend di VivaldiStudio.

Contratto v1: lavori asincroni, MusicXML inline ≤ 1 MB, DELETE esplicito, giudizio di qualità.
Variabili d'ambiente:
  OMR_API_KEY        chiave servizio-a-servizio (obbligatoria; per prove locali OMR_ALLOW_NO_AUTH=1)
  OMR_MAX_PARALLEL   lavori homr in parallelo (default 2: ~2,35 GB di RAM ciascuno)
  OMR_MAX_QUEUE      lavori in attesa oltre i quali si risponde 429 (default 20)
  OMR_RETENTION_S    dopo quanto si cancellano immagini e risultati (default 3600)
  SOURCE_URL         link al sorgente (AGPL: homr)
Nota: stato in memoria → un solo processo uvicorn (niente --workers > 1).
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import hmac
import importlib.metadata
import os
import secrets
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from fastapi import Depends, FastAPI, Header, HTTPException, Response
from pydantic import BaseModel, Field

from . import pipeline, quality

API_KEY = os.environ.get("OMR_API_KEY", "")
ALLOW_NO_AUTH = os.environ.get("OMR_ALLOW_NO_AUTH") == "1"
MAX_PARALLEL = int(os.environ.get("OMR_MAX_PARALLEL", "2"))
MAX_QUEUE = int(os.environ.get("OMR_MAX_QUEUE", "20"))
RETENTION_S = int(os.environ.get("OMR_RETENTION_S", "3600"))
SOURCE_URL = os.environ.get("SOURCE_URL", "")
MAX_PAGES = 10
MAX_FILE_BYTES = 15 * 1024 * 1024
INLINE_LIMIT = 1024 * 1024

if not API_KEY and not ALLOW_NO_AUTH:
    raise RuntimeError("OMR_API_KEY mancante (per prove locali: OMR_ALLOW_NO_AUTH=1)")


@dataclass
class Job:
    id: str
    images: list[tuple[str, bytes]] | None
    auto_rotate: bool
    status: str = "queued"
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    musicxml: str | None = None
    result: dict | None = None
    error: dict | None = None
    done: asyncio.Event = field(default_factory=asyncio.Event)


JOBS: dict[str, Job] = {}
_TASKS: set[asyncio.Task] = set()  # riferimenti forti: asyncio tiene solo riferimenti deboli ai task
_sem: asyncio.Semaphore
MAX_JOB_BYTES = 40 * 1024 * 1024  # tetto per lavoro: 20 lavori in coda restano < ~1 GB di immagini


def _auth(authorization: str = Header(default="")):
    if ALLOW_NO_AUTH and not API_KEY:
        return
    token = authorization.removeprefix("Bearer ").strip()
    if not token or not hmac.compare_digest(token, API_KEY):
        raise HTTPException(401, {"code": "UNAUTHORIZED", "message": "chiave mancante o errata"})


async def _run(job: Job):
    async with _sem:
        job.status, job.started = "processing", time.time()
        try:
            xml, info = await asyncio.to_thread(pipeline.transcribe, job.images, job.auto_rotate)
            q = quality.check(xml)
            job.musicxml = xml
            job.result = {
                "musicxmlUrl": f"/v1/jobs/{job.id}/musicxml",
                "parts": q["parts"],
                "quality": {"verdict": q["verdict"], "checks": info + q["checks"]},
            }
            if len(xml.encode()) <= INLINE_LIMIT:
                job.result["musicxml"] = xml
            job.status = "done"
        except pipeline.OMRError as e:
            job.status, job.error = "error", {"code": e.code, "message": str(e)}
        except Exception as e:  # noqa: BLE001
            job.status, job.error = "error", {"code": "OMR_FAILED", "message": type(e).__name__}
        finally:
            job.images = None  # le immagini non restano in memoria oltre il lavoro
            job.finished = time.time()
            job.done.set()


async def _janitor():
    while True:
        await asyncio.sleep(60)
        now = time.time()
        for jid in [j.id for j in JOBS.values() if now - j.created > RETENTION_S]:
            JOBS.pop(jid, None)


@asynccontextmanager
async def lifespan(_app):
    global _sem
    _sem = asyncio.Semaphore(MAX_PARALLEL)
    t = asyncio.create_task(_janitor())
    yield
    t.cancel()
    pipeline._reset_pool()  # chiude i processi di lavoro di homr


app = FastAPI(title="omr-homr", version="1.0.0", lifespan=lifespan)


class ImageIn(BaseModel):
    filename: str = Field(max_length=200)
    data_b64: str


class Options(BaseModel):
    autoRotate: bool = True


class JobIn(BaseModel):
    images: list[ImageIn] = Field(min_length=1, max_length=MAX_PAGES)
    options: Options = Options()


def _view(job: Job) -> dict:
    v = {"jobId": job.id, "status": job.status}
    if job.status == "done":
        r = dict(job.result)
        r["timingsMs"] = {"queue": int(((job.started or job.created) - job.created) * 1000),
                          "omr": int(((job.finished or 0) - (job.started or 0)) * 1000)}
        v["result"] = r
    if job.status == "error":
        v["error"] = job.error
    return v


@app.post("/v1/jobs", status_code=202, dependencies=[Depends(_auth)])
async def create_job(body: JobIn, response: Response):
    pending = sum(1 for j in JOBS.values() if j.status in ("queued", "processing"))
    if pending >= MAX_QUEUE + MAX_PARALLEL:
        response.headers["Retry-After"] = "30"
        raise HTTPException(429, {"code": "BUSY", "message": "coda piena"}, headers={"Retry-After": "30"})
    imgs = []
    for im in body.images:
        try:
            data = base64.b64decode(im.data_b64, validate=True)
        except (binascii.Error, ValueError):
            raise HTTPException(400, {"code": "INVALID_INPUT", "message": f"base64 non valido: {im.filename}"})
        if len(data) > MAX_FILE_BYTES:
            raise HTTPException(413, {"code": "TOO_LARGE", "message": f"{im.filename} supera 15 MB"})
        imgs.append((im.filename, data))
    if sum(len(d) for _, d in imgs) > MAX_JOB_BYTES:
        raise HTTPException(413, {"code": "TOO_LARGE", "message": "il lavoro supera 40 MB in totale"})
    job = Job(id="omr_" + secrets.token_urlsafe(12), images=imgs, auto_rotate=body.options.autoRotate)
    JOBS[job.id] = job
    task = asyncio.create_task(_run(job))
    _TASKS.add(task)
    task.add_done_callback(_TASKS.discard)
    return {"jobId": job.id, "status": job.status}


def _get(job_id: str) -> Job:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, {"code": "NOT_FOUND", "message": "lavoro inesistente o scaduto"})
    return job


@app.get("/v1/jobs/{job_id}", dependencies=[Depends(_auth)])
async def get_job(job_id: str, wait: int = 0):
    job = _get(job_id)
    if wait > 0 and not job.done.is_set():
        try:
            await asyncio.wait_for(job.done.wait(), timeout=min(wait, 25))
        except asyncio.TimeoutError:
            pass
    return _view(job)


@app.get("/v1/jobs/{job_id}/musicxml", dependencies=[Depends(_auth)])
async def get_musicxml(job_id: str):
    job = _get(job_id)
    if job.status != "done":
        raise HTTPException(409, {"code": "NOT_READY", "message": f"stato: {job.status}"})
    return Response(job.musicxml, media_type="application/vnd.recordare.musicxml+xml")


@app.delete("/v1/jobs/{job_id}", status_code=204, dependencies=[Depends(_auth)])
async def delete_job(job_id: str):
    JOBS.pop(job_id, None)
    return Response(status_code=204)


@app.get("/healthz")
async def healthz():
    return {"ok": True, "homr": importlib.metadata.version("homr"),
            "pending": sum(1 for j in JOBS.values() if j.status in ("queued", "processing"))}


@app.get("/source")
async def source():
    return {"license": "homr è AGPL-3.0; questo servizio lo usa senza modifiche",
            "source": SOURCE_URL or "da pubblicare (vedi README)", "homr": "https://github.com/liebharc/homr"}
