import base64
import io
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

os.environ.setdefault("OMR_API_KEY", "chiave-di-prova")
from fastapi.testclient import TestClient  # noqa: E402

from app import main, photo  # noqa: E402

U = 14                                 # interlinea in pixel


def page(staves=6, paper=225):
    """Foglio con righi, teste di nota e gambi."""
    im = Image.new("L", (1100, 200 + staves * 170), paper)
    d = ImageDraw.Draw(im)
    for s in range(staves):
        y = 100 + s * 170
        for k in range(5):
            d.line((100, y + k * U, 1000, y + k * U), fill=30, width=2)
        for n in range(12):
            x, c = 170 + n * 65, y + (n % 5) * U
            d.ellipse((x, c - 6, x + 16, c + 6), fill=20)
            d.line((x + 15, c, x + 15, c - 45), fill=20, width=2)
    return im


def codes(im):
    return [i["code"] for i in photo.check(im.convert("RGB"))]


def dark_from(im, x, value):
    a = np.asarray(im).copy()
    a[:, x:] = value
    return Image.fromarray(a)


def test_foglio_pulito_nessun_avviso():
    assert codes(page()) == [] and codes(page(paper=150)) == [] and codes(page(staves=1)) == []


def test_bordo_nero_addosso_ai_righi_a_destra_e_a_sinistra():
    right = dark_from(page(), 1005, 15)
    assert [(i["code"], i["side"]) for i in photo.check(right.convert("RGB"))] == [("EDGE", "right")]
    left = right.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    assert [(i["code"], i["side"]) for i in photo.check(left.convert("RGB"))] == [("EDGE", "left")]


def test_bordo_lontano_dai_righi_va_bene():
    assert codes(dark_from(page(), 1060, 15)) == []


def shade(im, low):
    a = np.asarray(im).astype(float)
    y = np.linspace(0, 1, a.shape[0])[:, None]
    return Image.fromarray((a * (1 - (1 - low) * np.clip((y - .4) / .2, 0, 1))).astype("uint8"))


def test_ombra_forte_dice_quali_righi_ombra_leggera_tace():
    dark = photo.check(shade(page(), .25).convert("RGB"))
    assert [i["code"] for i in dark] == ["SHADOW"] and dark[0]["staves"][-1] == 6 and 1 not in dark[0]["staves"]
    assert codes(shade(page(), .7)) == []


def test_sfocata_o_senza_righi():
    assert codes(page().filter(ImageFilter.GaussianBlur(5))) == ["BLURRED"]
    assert codes(Image.new("L", (900, 900), 220)) == ["BLURRED"]


def test_altro_foglio_storto():
    im = page(staves=3)
    big = Image.new("L", (1100, 1300), 225)
    big.paste(im.crop((0, 0, 1100, 600)), (0, 0))
    big.paste(im.rotate(14, expand=True, fillcolor=225).resize((1100, 700)).crop((0, 0, 1100, 650)), (0, 640))
    assert "OTHER_SHEET" in codes(big)


def test_foglio_di_lato_avviso_senza_posizione():
    side = dark_from(page(), 1005, 15).rotate(90, expand=True)
    assert photo.check(side.convert("RGB")) == [{"code": "EDGE"}]


def test_indirizzo():
    auth = {"Authorization": "Bearer chiave-di-prova"}

    def item(im):
        b = io.BytesIO()
        im.convert("RGB").save(b, "PNG")
        return {"filename": "a.png", "data_b64": base64.b64encode(b.getvalue()).decode()}

    with TestClient(main.app) as c:
        body = {"images": [item(page()), item(dark_from(page(), 1005, 15))]}
        assert c.post("/v1/photo-check", json=body).status_code == 401
        r = c.post("/v1/photo-check", json=body, headers=auth)
        assert r.status_code == 200 and [[i["code"] for i in p["issues"]] for p in r.json()["pages"]] == [[], ["EDGE"]]
        bad = {"images": [{"filename": "a.png", "data_b64": base64.b64encode(b"ciao").decode()}]}
        assert c.post("/v1/photo-check", json=bad, headers=auth).status_code == 400
        assert not main.JOBS
