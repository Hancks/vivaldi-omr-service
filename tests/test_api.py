"""Servizio completo via HTTP con homr vero sulle pagine della prova sul campo (lento: ~1 min).

Attese ricavate da un confronto con trascrizioni verificate a mano (2026-11-28).
Le immagini di prova (tests/fixtures) NON sono nel repository pubblico: contengono spartiti protetti da diritto d'autore
e nomi scritti a mano. Senza la cartella, questi test vengono saltati.
"""
import base64
import os
import time

import pytest

os.environ["OMR_API_KEY"] = "chiave-di-prova"
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

FIX = os.path.join(os.path.dirname(__file__), "fixtures")
if not os.path.isdir(FIX):
    pytest.skip("immagini di prova non presenti (escluse dal repository pubblico)", allow_module_level=True)
AUTH = {"Authorization": "Bearer chiave-di-prova"}


def b64(name):
    return base64.b64encode(open(os.path.join(FIX, name), "rb").read()).decode()


def run(client, name, **opts):
    r = client.post("/v1/jobs", json={"images": [{"filename": name, "data_b64": b64(name)}], "options": opts}, headers=AUTH)
    assert r.status_code == 202, r.text
    jid = r.json()["jobId"]
    t0 = time.time()
    while True:
        j = client.get(f"/v1/jobs/{jid}?wait=25", headers=AUTH).json()
        if j["status"] in ("done", "error"):
            return jid, j
        assert time.time() - t0 < 300


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_senza_chiave_401(client):
    assert client.post("/v1/jobs", json={"images": []}).status_code == 401
    assert client.get("/v1/jobs/x", headers={"Authorization": "Bearer sbagliata"}).status_code == 401


def test_input_non_valido(client):
    r = client.post("/v1/jobs", json={"images": [{"filename": "a.png", "data_b64": "%%%"}]}, headers=AUTH)
    assert r.status_code == 400 and r.json()["detail"]["code"] == "INVALID_INPUT"
    assert client.post("/v1/jobs", json={"images": []}, headers=AUTH).status_code == 422


def test_foto_buona_ok_con_musicxml_inline_e_delete(client):
    jid, j = run(client, "2_foto_buona_simplesong4voci.png")
    assert j["status"] == "done", j
    res = j["result"]
    assert res["quality"]["verdict"] == "ok", res["quality"]
    assert [p["measures"] for p in res["parts"]] == [16, 16, 16, 16]
    assert res["musicxml"].lstrip().startswith("<?xml")
    assert client.get(res["musicxmlUrl"], headers=AUTH).status_code == 200
    assert client.delete(f"/v1/jobs/{jid}", headers=AUTH).status_code == 204
    assert client.get(f"/v1/jobs/{jid}", headers=AUTH).status_code == 404


def test_foto_sporca_sospetta(client):
    _, j = run(client, "3_foto_sporca_stillenacht.png")
    assert j["status"] == "done"
    assert j["result"]["quality"]["verdict"] == "suspect"
    assert any(c["code"] == "BAR_DURATION_MISMATCH" for c in j["result"]["quality"]["checks"])


def test_foto_di_lato_viene_ruotata(client):
    _, j = run(client, "4_foto_di_lato_gliangeli.jpg")
    assert j["status"] == "done", j
    checks = j["result"]["quality"]["checks"]
    assert {"code": "ROTATED", "page": 1, "degrees": 90} in checks or {"code": "ROTATED", "page": 1, "degrees": 270} in checks
    assert j["result"]["parts"][0]["measures"] == 27


def test_foto_ipad_orizzontale_foglio_di_lato(client):
    """Foto vera dall'app (2026-12-20): iPad tenuto in orizzontale sopra un foglio verticale → foglio di lato.
    homr «trova righi» nelle stanghette e legge spazzatura: il vecchio ritento (solo su NO_STAFF) non scattava."""
    _, j = run(client, "5_foto_ipad_orizzontale_simplesong.jpg")
    assert j["status"] == "done", j
    res = j["result"]
    assert res["quality"]["verdict"] == "ok", res["quality"]
    assert any(c["code"] == "ROTATED" for c in res["quality"]["checks"])
    assert len(res["parts"]) == 4 and all(p["measures"] == 16 for p in res["parts"]), res["parts"]
    assert res["musicxml"].count("<pitch>") > 250


def test_orientamento_rilevato_sulle_foto():
    from PIL import Image
    from app import pipeline
    dritte = ["1_pdf_pulito_oldcastle.png", "2_foto_buona_simplesong4voci.png", "3_foto_sporca_stillenacht.png"]
    di_lato = ["4_foto_di_lato_gliangeli.jpg", "5_foto_ipad_orizzontale_simplesong.jpg"]
    for n in dritte:
        im = Image.open(os.path.join(FIX, n))
        assert not pipeline.is_sideways(im), n
        assert pipeline.is_sideways(im.rotate(90, expand=True)), n + " ruotata"
    for n in di_lato:
        im = Image.open(os.path.join(FIX, n))
        assert pipeline.is_sideways(im), n
        assert not pipeline.is_sideways(im.rotate(90, expand=True)), n + " raddrizzata"


def test_foto_di_lato_senza_rotazione_fallisce(client):
    _, j = run(client, "4_foto_di_lato_gliangeli.jpg", autoRotate=False)
    assert j["status"] == "error" and j["error"]["code"] == "NO_STAFF_FOUND"


def test_due_pagine_unite(client):
    imgs = [{"filename": n, "data_b64": b64(n)} for n in ("2_foto_buona_simplesong4voci.png", "2_foto_buona_simplesong4voci.png")]
    jid = client.post("/v1/jobs", json={"images": imgs}, headers=AUTH).json()["jobId"]
    while (j := client.get(f"/v1/jobs/{jid}?wait=25", headers=AUTH).json())["status"] not in ("done", "error"):
        pass
    assert [p["measures"] for p in j["result"]["parts"]] == [32, 32, 32, 32]


def test_healthz_e_source(client):
    assert client.get("/healthz").json()["homr"] == "0.7.1"
    assert "AGPL" in client.get("/source").json()["license"]
