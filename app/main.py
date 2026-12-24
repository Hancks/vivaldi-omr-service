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
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import photo, pipeline, quality

API_KEY = os.environ.get("OMR_API_KEY", "")
ALLOW_NO_AUTH = os.environ.get("OMR_ALLOW_NO_AUTH") == "1"
MAX_PARALLEL = int(os.environ.get("OMR_MAX_PARALLEL", "2"))
MAX_QUEUE = int(os.environ.get("OMR_MAX_QUEUE", "20"))
RETENTION_S = int(os.environ.get("OMR_RETENTION_S", "3600"))
SOURCE_URL = os.environ.get("SOURCE_URL", "")
MAX_PAGES = 3  # decisione 2026-11-30: per un esercizio bastano; contano anche le pagine dei PDF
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
    cancelled: bool = False


JOBS: dict[str, Job] = {}
_TASKS: set[asyncio.Task] = set()  # riferimenti forti: asyncio tiene solo riferimenti deboli ai task
_sem: asyncio.Semaphore
_check_sem: asyncio.Semaphore
MAX_JOB_BYTES = 40 * 1024 * 1024  # tetto per lavoro: 20 lavori in coda restano < ~1 GB di immagini
MAX_B64_CHARS = (MAX_FILE_BYTES + 2) // 3 * 4  # base64 di un file da 15 MB
MAX_BODY_BYTES = MAX_JOB_BYTES * 4 // 3 + 1024 * 1024  # base64 di un lavoro da 40 MB + JSON


def _auth(authorization: str = Header(default="")):
    if ALLOW_NO_AUTH and not API_KEY:
        return
    token = authorization.removeprefix("Bearer ").strip()
    if not token or not hmac.compare_digest(token, API_KEY):
        raise HTTPException(401, {"code": "UNAUTHORIZED", "message": "chiave mancante o errata"})


async def _run(job: Job):
    async with _sem:
        if job.cancelled:            # cancellato mentre era in coda: non occupa homr
            job.images = None
            job.done.set()
            return
        job.status, job.started = "processing", time.time()
        try:
            xml, info = await asyncio.to_thread(pipeline.transcribe, job.images, job.auto_rotate, MAX_PAGES)
            q = quality.check(xml)
            job.musicxml = xml
            job.result = {
                "musicxmlUrl": f"/v1/jobs/{job.id}/musicxml",
                "parts": q["parts"],
                "quality": {"verdict": "suspect" if any(c.get("code") == "PAGE_PART_MISMATCH" for c in info)
                            else q["verdict"], "checks": info + q["checks"]},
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
    global _sem, _check_sem
    _sem = asyncio.Semaphore(MAX_PARALLEL)
    _check_sem = asyncio.Semaphore(1)
    t = asyncio.create_task(_janitor())
    yield
    t.cancel()
    pipeline._reset_pool()  # chiude i processi di lavoro di homr


app = FastAPI(title="omr-homr", version="1.2.0", lifespan=lifespan)


class BodyLimit:
    """Tetto al corpo della richiesta applicato DENTRO il servizio (non solo da Caddy):
    - Content-Length oltre il tetto → 413 prima di leggere;
    - corpo senza Content-Length (chunked) → i byte vengono contati man mano e si risponde 413 appena si supera."""

    def __init__(self, app, limit: int):
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        cl = dict(scope.get("headers") or []).get(b"content-length")
        if cl is not None:
            try:
                too_big = int(cl) > self.limit
            except ValueError:
                return await JSONResponse({"detail": {"code": "INVALID_INPUT", "message": "Content-Length non valido"}},
                                          400)(scope, receive, send)
            if too_big:
                return await self._413(scope, receive, send)
        seen = 0
        started = False
        rejected = False

        async def guarded_send(msg):
            nonlocal started
            if rejected:
                return  # abbiamo già risposto 413: la risposta dell'app si scarta
            if msg["type"] == "http.response.start":
                started = True
            await send(msg)

        async def limited_receive():
            nonlocal seen, rejected
            if rejected:
                return {"type": "http.disconnect"}
            msg = await receive()
            if msg["type"] == "http.request":
                seen += len(msg.get("body", b""))
                if seen > self.limit:
                    # si risponde 413 SUBITO e all'app si dice che il cliente se n'è andato: smette di leggere
                    if not started:
                        await self._413(scope, receive, send)
                    rejected = True
                    return {"type": "http.disconnect"}
            return msg

        try:
            await self.app(scope, limited_receive, guarded_send)
        except Exception:
            if not rejected:
                raise

    @staticmethod
    async def _413(scope, receive, send):
        await JSONResponse({"detail": {"code": "TOO_LARGE", "message": "richiesta troppo grande"}}, 413)(scope, receive, send)


app.add_middleware(BodyLimit, limit=MAX_BODY_BYTES)


class ImageIn(BaseModel):
    filename: str = Field(max_length=200)
    data_b64: str = Field(max_length=MAX_B64_CHARS)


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
    pending = len(_TASKS)   # lavori davvero in coda/in corso (anche quelli cancellati ma ancora in homr)
    if pending >= MAX_QUEUE + MAX_PARALLEL:
        response.headers["Retry-After"] = "30"
        raise HTTPException(429, {"code": "BUSY", "message": "coda piena"}, headers={"Retry-After": "30"})
    imgs = _decode(body)
    try:
        pages = sum([await asyncio.to_thread(pipeline.count_pages, d, fn) for fn, d in imgs])
    except pipeline.OMRError as e:
        raise HTTPException(400, {"code": e.code, "message": str(e)})
    if pages > MAX_PAGES:
        raise HTTPException(413, {"code": "TOO_MANY_PAGES", "message": f"{pages} pagine: massimo {MAX_PAGES} per lavoro"})
    job = Job(id="omr_" + secrets.token_urlsafe(12), images=imgs, auto_rotate=body.options.autoRotate)
    JOBS[job.id] = job
    task = asyncio.create_task(_run(job))
    _TASKS.add(task)
    task.add_done_callback(_TASKS.discard)
    return {"jobId": job.id, "status": job.status}


def _check_photo(name: str, data: bytes) -> list[dict]:
    if data[:5] == b"%PDF-":
        return []                      # un PDF non è una foto
    return photo.check(pipeline._open_image(data, name))


@app.post("/v1/photo-check", dependencies=[Depends(_auth)])
async def photo_check(body: JobIn):
    """Cosa può rovinare la lettura, pagina per pagina. Non legge la musica e non blocca nulla: decide l'utente."""
    pages = []
    async with _check_sem:
        for name, data in _decode(body):
            try:
                pages.append({"issues": await asyncio.to_thread(_check_photo, name, data)})
            except pipeline.OMRError as e:
                raise HTTPException(400, {"code": e.code, "message": str(e)})
    return {"pages": pages}


def _decode(body: JobIn) -> list[tuple[str, bytes]]:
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
    return imgs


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
    job = JOBS.pop(job_id, None)
    if job is not None:
        job.cancelled = True         # se è ancora in coda non partirà; le immagini si liberano subito
        if job.status == "queued":
            job.images = None
    return Response(status_code=204)


@app.get("/healthz")
async def healthz():
    return {"ok": True, "homr": importlib.metadata.version("homr"),
            "pending": sum(1 for j in JOBS.values() if j.status in ("queued", "processing"))}


@app.get("/source")
async def source():
    return {"license": "homr è AGPL-3.0; questo servizio non ne modifica i file; a runtime filtra l'unione dei righi (app/staff_links.py)",
            "source": SOURCE_URL or "da pubblicare (vedi README)", "homr": "https://github.com/liebharc/homr"}
