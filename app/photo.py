"""Controllo della foto PRIMA della lettura: dice cosa può rovinarla, non la blocca mai (decisione utente 2026-12-24).

Avvisi:  EDGE (striscia o bordo scuro addosso ai righi, side=left|right) · OTHER_SHEET (righi di un altro foglio, storti)
         SHADOW (righi in ombra) · BLURRED (righi sbiaditi o non riconoscibili). «staves» = righi interessati, da 1 dall'alto.
Soglie misurate 2026-12-24 (design log 2026-12-24-gruppi-irregolari): sfocata e ombra dal punto in cui la lettura scende
sotto il 99%, le altre sulle foto vere.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .second_read import staff_unit

SHADOW = 0.45         # luce del rigo / luce della pagina: a 0,42 si legge ancora il 99,4%, a 0,27 il 50%
FAINT = 0.18          # contrasto delle righe: a 0,23 il 99,4%, a 0,13 il 54%
COVERED = 0.6         # quello che copre la fine del rigo è molto più scuro della carta
STRIP = 0.77          # striscia grigia addosso ai righi…
STRIP_STEP = 0.03     # …con un bordo riconoscibile: strisce 0,04-0,05, ombre 0,005-0,015
OTHER_ANGLE = 7       # gradi: sotto è un foglio curvo, non un altro foglio
MIN_STAFF = 12        # lunghezza minima di un rigo, in interlinee
MAX_SIDE = 2600       # la foto si misura rimpicciolita


@dataclass
class Staff:
    points: np.ndarray         # (x, y della riga centrale, interlinea)

    @property
    def length(self) -> float:
        return float(self.points[-1, 0] - self.points[0, 0])

    @property
    def y(self) -> float:
        return float(self.points[:, 1].mean())

    @property
    def angle(self) -> float:
        return math.degrees(math.atan(np.polyfit(self.points[:, 0], self.points[:, 1], 1)[0]))


def _background(gray: np.ndarray, unit: float) -> np.ndarray:
    import cv2

    k = int(1.8 * unit) | 1
    return cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))


def find_staves(gray: np.ndarray, unit: float) -> list[Staff]:
    """Cinque righe lunghe a distanza uguale, seguite colonna per colonna."""
    import cv2

    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, int(4 * unit) | 1, 12)
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, int(6 * unit)), np.uint8))
    lines = cv2.dilate(lines, np.ones((3, max(1, int(2 * unit))), np.uint8))
    rows: list[list[tuple]] = []
    for x in range(0, gray.shape[1], max(4, int(unit / 2))):
        edges = np.flatnonzero(np.diff(np.r_[0, (lines[:, x] > 0).astype(np.int8), 0]))
        middle, i = (edges[::2] + edges[1::2]) / 2, 0
        while i + 5 <= len(middle):
            gaps = np.diff(middle[i:i + 5])
            if gaps.max() - gaps.min() > max(2.5, .25 * unit) or not .6 * unit < gaps.mean() < 1.6 * unit:
                i += 1
                continue
            p = (x, middle[i + 2], gaps.mean())
            near = [r for r in rows if x - r[-1][0] < 12 * unit and abs(p[1] - r[-1][1]) < 1.2 * unit]
            if near:
                min(near, key=lambda r: abs(p[1] - r[-1][1])).append(p)
            else:
                rows.append([p])
            i += 5
    found = [Staff(np.array(r)) for r in rows if r[-1][0] - r[0][0] >= MIN_STAFF * unit]
    return sorted(found, key=lambda s: s.y)


def _paper(back: np.ndarray, staff: Staff, unit: float) -> float:
    return float(np.median([np.median(back[int(max(0, y - 2 * unit)):int(y + 2 * unit) + 1, int(x)]) for x, y, _ in staff.points[::3]]))


def _edge(gray: np.ndarray, back: np.ndarray, staff: Staff, unit: float, sign: int) -> tuple[float, float, float]:
    """(quanto è scuro sul rigo, quanto è scuro anche sopra e sotto, quanto è netto il bordo) alla fine del rigo; 1 = come la carta."""
    h, w = gray.shape
    x0, y0, _ = staff.points[0 if sign < 0 else -1]
    paper = max(1.0, _paper(back, staff, unit))
    xs = np.arange(int(x0 - unit), int(x0 + 1.75 * unit) + 1) if sign > 0 else np.arange(int(x0 + unit), int(x0 - 1.75 * unit) - 1, -1)
    xs = xs[(xs >= 0) & (xs < w)]
    if not len(xs):
        return 1.0, 1.0, 0.0

    def profile(img, a, b):
        band = img[int(np.clip(y0 + a * unit, 0, h - 1)):int(np.clip(y0 + b * unit, 1, h)) + 1][:, xs]
        return np.median(band, axis=0) / paper

    on = profile(back, -2, 2)
    around = np.max([profile(back, a, b) for a, b in ((-5.5, -3.5), (-1.5, 1.5), (3.5, 5.5))], axis=0)
    raw = [profile(gray, a, b) for a, b in ((-5.5, -3.5), (3.5, 5.5))]      # fuori dal rigo: lì non ci sono righe né note
    k = max(2, int(round(.4 * unit)))
    step = min(float((p[:-k] - p[k:]).max()) if len(p) > k else 0.0 for p in raw)
    return float(on.min()), float(around.min()), step


def _other_sheet(gray: np.ndarray, staves: list[Staff], unit: float) -> bool:
    """Righi con un'altra inclinazione: si gira la foto e si cerca se ne compaiono dove prima non ce n'erano."""
    import cv2

    h, w = gray.shape
    tilt = float(np.median([s.angle for s in staves]))
    known, xs = np.zeros((h, w), np.uint8), np.arange(0, w, 8)
    for s in staves:
        line = np.polyval(np.polyfit(s.points[:, 0], s.points[:, 1], 2), xs)
        cv2.polylines(known, [np.c_[xs, line].astype(np.int32)], False, 1, int(6 * unit))
    for degrees in (-20, -16, -12, -8, 8, 12, 16, 20):
        turn = cv2.getRotationMatrix2D((w / 2, h / 2), degrees + tilt, 1)
        back = cv2.invertAffineTransform(turn)
        for s in find_staves(cv2.warpAffine(gray, turn, (w, h), borderValue=200), unit):
            at = (back @ np.c_[s.points[:, :2], np.ones(len(s.points))].T).T.astype(int)
            on_known = known[at[:, 1].clip(0, h - 1), at[:, 0].clip(0, w - 1)].mean()
            if s.length > 14 * unit and abs(s.angle) < 2.5 and abs(degrees - s.angle) >= OTHER_ANGLE and on_known < .3:
                return True
    return False


def measure(img: Image.Image) -> dict | None:
    """Le misure grezze della foto dritta; None = nessun rigo riconosciuto."""
    img = img.convert("L")
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE))
    gray = np.asarray(img)
    unit = staff_unit(gray)
    if not unit:
        return None
    back = _background(gray, unit)
    flat = np.minimum(gray.astype(np.float32) / np.maximum(back, 1) * 255, 255).astype(np.uint8)   # i righi si trovano anche in ombra
    staves = find_staves(flat, unit)
    if not staves:
        return None
    contrast = []
    for s in staves:
        for x, y, _ in s.points[::5]:
            c = flat[int(max(0, y - .5 * unit)):int(y + .5 * unit) + 1, int(x)].astype(float)
            contrast.append((c.max() - c.min()) / 255)
    light = np.array([_paper(back, s, unit) for s in staves])
    return {"staves": len(staves), "unit": unit, "contrast": float(np.percentile(contrast, 10)),
            "light": light / max(1.0, float(np.percentile(light, 90))),
            "left": [_edge(gray, back, s, unit, -1) for s in staves], "right": [_edge(gray, back, s, unit, 1) for s in staves],
            "other": _other_sheet(gray, staves, unit)}


def judge(m: dict | None) -> list[dict]:
    if m is None or m["contrast"] < FAINT:
        return [{"code": "BLURRED"}]
    out: list[dict] = []
    for side in ("left", "right"):
        gray = [n for n, (_, around, _) in enumerate(m[side], 1) if around < STRIP]
        strip = bool(gray) and float(np.median([m[side][n - 1][2] for n in gray])) >= STRIP_STEP
        bad = [n for n, (on, _, _) in enumerate(m[side], 1) if on < COVERED or (strip and n in gray)]
        if len(bad) >= min(2, m["staves"]):
            out.append({"code": "EDGE", "side": side, "staves": bad})
    dark = [n for n, v in enumerate(m["light"], 1) if v < SHADOW]
    if dark:
        out.append({"code": "SHADOW", "staves": dark})
    if m["other"]:
        out.append({"code": "OTHER_SHEET"})
    return out


def check(img: Image.Image) -> list[dict]:
    from .pipeline import is_sideways

    if is_sideways(img):          # quale lato è l'alto non si sa ancora: l'avviso si dà senza posizione
        return [{"code": i["code"]} for i in judge(measure(img.rotate(90, expand=True)))]
    return judge(measure(img))
