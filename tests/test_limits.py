"""Limiti di sicurezza (revisione 2026-11-30): pagine, pixel, dimensione del corpo, processi bloccati. Veloci, senza homr."""
import base64
import io
import os
import threading
import time

import pytest
from PIL import Image

os.environ.setdefault("OMR_API_KEY", "chiave-di-prova")
from fastapi.testclient import TestClient  # noqa: E402

from app import main, pipeline  # noqa: E402
from tests import _workers  # noqa: E402

AUTH = {"Authorization": "Bearer chiave-di-prova"}


def png(w=10, h=10) -> bytes:
    b = io.BytesIO()
    Image.new("L", (w, h), 255).save(b, "PNG")
    return b.getvalue()


def pdf(pages: int, w_pt=595, h_pt=842) -> bytes:
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument.new()
    for _ in range(pages):
        doc.new_page(w_pt, h_pt)
    b = io.BytesIO()
    doc.save(b)
    return b.getvalue()


# --- pagine: massimo 3 per lavoro, contando le pagine dei PDF ---

def test_max_pagine_e_3():
    assert main.MAX_PAGES == 3


def test_conta_pagine_immagini_e_pdf():
    assert pipeline.count_pages(png(), "a.png") == 1
    assert pipeline.count_pages(pdf(2), "a.pdf") == 2


def test_pdf_con_troppe_pagine_rifiutato_subito():
    with TestClient(main.app) as c:
        r = c.post("/v1/jobs", headers=AUTH, json={"images": [
            {"filename": "a.pdf", "data_b64": base64.b64encode(pdf(4)).decode()}]})
    assert r.status_code == 413 and r.json()["detail"]["code"] == "TOO_MANY_PAGES"


def test_immagine_piu_pdf_oltre_3_rifiutato():
    with TestClient(main.app) as c:
        r = c.post("/v1/jobs", headers=AUTH, json={"images": [
            {"filename": "a.png", "data_b64": base64.b64encode(png()).decode()},
            {"filename": "b.pdf", "data_b64": base64.b64encode(pdf(3)).decode()}]})
    assert r.status_code == 413 and r.json()["detail"]["code"] == "TOO_MANY_PAGES"


def test_quattro_immagini_rifiutate():
    img = {"filename": "a.png", "data_b64": base64.b64encode(png()).decode()}
    with TestClient(main.app) as c:
        assert c.post("/v1/jobs", headers=AUTH, json={"images": [img] * 4}).status_code == 422


# --- pixel: niente bombe di decompressione ---

def test_immagine_oltre_tetto_pixel_rifiutata(monkeypatch):
    monkeypatch.setattr(pipeline, "MAX_PAGE_PIXELS", 50 * 50)
    with pytest.raises(pipeline.OMRError) as e:
        list(pipeline.iter_pages([("a.png", png(100, 100))]))
    assert e.value.code == "TOO_LARGE"


def test_immagine_entro_tetto_ok(monkeypatch):
    monkeypatch.setattr(pipeline, "MAX_PAGE_PIXELS", 50 * 50)
    pages = list(pipeline.iter_pages([("a.png", png(40, 40))]))
    assert len(pages) == 1 and pages[0].size == (40, 40)


def test_pdf_gigante_renderizzato_entro_tetto(monkeypatch):
    monkeypatch.setattr(pipeline, "MAX_PAGE_PIXELS", 1_000_000)
    (page,) = list(pipeline.iter_pages([("a.pdf", pdf(1, 14400, 14400))]))  # 200×200 pollici
    w, h = page.size
    assert w * h <= 1_000_000


def test_pdf_a4_resta_a_300_dpi():
    (page,) = list(pipeline.iter_pages([("a.pdf", pdf(1))]))
    assert abs(page.size[0] - 2479) <= 2  # 595 pt · 300/72


def test_iter_pages_e_pigro():
    it = pipeline.iter_pages([("a.pdf", pdf(2))])
    first = next(it)
    assert first is not None  # la seconda pagina non è ancora stata disegnata


# --- corpo della richiesta: tetto prima di leggerlo tutto ---

def test_corpo_troppo_grande_413_senza_leggerlo():
    with TestClient(main.app) as c:
        r = c.post("/v1/jobs", headers={**AUTH, "Content-Length": str(main.MAX_BODY_BYTES + 1)},
                   content=b"{}")
    assert r.status_code == 413


def test_base64_oltre_limite_rifiutato_dallo_schema():
    assert main.ImageIn.model_fields["data_b64"].metadata  # ha un max_length
    lim = [m.max_length for m in main.ImageIn.model_fields["data_b64"].metadata if hasattr(m, "max_length")][0]
    assert lim >= main.MAX_FILE_BYTES * 4 // 3 and lim < main.MAX_FILE_BYTES * 4 // 3 + 16


def test_tetto_corpo_coerente_con_tetto_lavoro():
    assert main.MAX_BODY_BYTES >= main.MAX_JOB_BYTES * 4 // 3


# --- processi bloccati: il timeout li UCCIDE e non fa fallire gli altri lavori ---

@pytest.fixture
def pool_piccolo(monkeypatch):
    monkeypatch.setattr(pipeline, "WORKERS", 2)
    pipeline._reset_pool()
    yield
    pipeline._reset_pool()


def test_timeout_uccide_il_processo(pool_piccolo, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "PAGE_TIMEOUT_S", 3)
    pidfile = tmp_path / "pid"
    with pytest.raises(pipeline.OMRError) as e:
        pipeline.run_in_pool(_workers.pid_then_hang, str(pidfile))
    assert e.value.code == "TIMEOUT"
    pid = int(pidfile.read_text())
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    pytest.fail(f"il processo {pid} è ancora vivo dopo il timeout")


def test_reset_non_fa_fallire_il_lavoro_innocente(pool_piccolo, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "PAGE_TIMEOUT_S", 4)
    out = {}

    def innocente():
        try:
            out["v"] = pipeline.run_in_pool(_workers.sleep_then, (2.5, "ok"))
        except Exception as e:  # noqa: BLE001
            out["v"] = e

    pipeline._get_pool()  # pool pronto prima di far partire i due lavori
    t = threading.Thread(target=innocente)
    t.start()
    with pytest.raises(pipeline.OMRError):
        pipeline.run_in_pool(_workers.pid_then_hang, str(tmp_path / "pid"))  # timeout → reset del pool
    t.join(30)
    assert out.get("v") == "ok", out


def test_corpo_chunked_oltre_tetto_413(monkeypatch):
    """Senza Content-Length (invio a pezzi) il tetto vale lo stesso."""
    def pezzi():
        for _ in range(4):
            yield b" " * (main.MAX_BODY_BYTES // 3)
    with TestClient(main.app) as c:
        r = c.post("/v1/jobs", headers={**AUTH, "Content-Type": "application/json"}, content=pezzi())
    assert r.status_code == 413


def test_pdf_in_parallelo_da_piu_thread():
    """PDFium non è thread-safe: contare/disegnare PDF da più thread insieme non deve rompersi."""
    from concurrent.futures import ThreadPoolExecutor
    data = pdf(2)

    def lavoro(_):
        assert pipeline.count_pages(data, "a.pdf") == 2
        return [p.size for p in pipeline.iter_pages([("a.pdf", data)])]

    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lavoro, range(24)))
    assert all(len(r) == 2 for r in res)


def test_pagine_con_parti_diverse_segnalate(monkeypatch):
    one = '<score-partwise><part-list/><part id="P1"><measure number="1"/></part></score-partwise>'
    two = ('<score-partwise><part-list/><part id="P1"><measure number="1"/></part>'
           '<part id="P2"><measure number="1"/></part></score-partwise>')
    seq = iter([one, two])
    monkeypatch.setattr(pipeline, "page_to_musicxml", lambda img, wd, i, bar_length=None: (next(seq), 0))
    _, info = pipeline.transcribe([("a.png", png()), ("b.png", png())])
    assert any(c["code"] == "PAGE_PART_MISMATCH" for c in info)


def test_lavoro_cancellato_in_coda_non_parte(monkeypatch):
    import asyncio
    calls = []
    monkeypatch.setattr(pipeline, "transcribe", lambda *a, **k: calls.append(1) or ("<x/>", []))

    async def scenario():
        main._sem = asyncio.Semaphore(1)
        job = main.Job(id="omr_t", images=[("a.png", b"x")], auto_rotate=False)
        job.cancelled = True
        await main._run(job)
        return job
    job = asyncio.run(scenario())
    assert calls == [] and job.images is None and job.done.is_set()
