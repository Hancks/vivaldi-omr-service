"""Controlli di qualità su un MusicXML prodotto da homr (senza dipendenze esterne: solo ElementTree).

Servono al chiamante per decidere se chiedere una seconda lettura con un altro motore: verdetto `ok` oppure `suspect`.
Controlli v1:
- BAR_DURATION_MISMATCH: una battuta interna non dura quanto dice il tempo (es. 3/4 → 3 quarti).
  La prima e l'ultima battuta di ogni parte sono escluse (anacrusi / battuta finale incompleta sono normali).
- PART_MEASURE_COUNT_MISMATCH: le parti non hanno tutte lo stesso numero di battute.
- NO_MEASURES: nessuna battuta letta.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET  # solo per i tipi
from fractions import Fraction

from defusedxml.ElementTree import fromstring as safe_fromstring


def _measure_length(measure: ET.Element, divisions: int) -> Fraction:
    """Durata effettiva della battuta in quarti: massimo raggiunto dal cursore (gestisce <backup>/<forward>/<chord/>)."""
    pos = Fraction(0)
    longest = Fraction(0)
    for el in measure:
        if el.tag == "note":
            if el.find("grace") is not None:
                continue
            dur_el = el.find("duration")
            if dur_el is None or not (dur_el.text or "").strip():
                continue
            dur = Fraction(int(dur_el.text), divisions)
            if el.find("chord") is not None:
                continue  # stessa posizione della nota precedente
            pos += dur
        elif el.tag == "backup":
            pos -= Fraction(int(el.findtext("duration", "0")), divisions)
        elif el.tag == "forward":
            pos += Fraction(int(el.findtext("duration", "0")), divisions)
        longest = max(longest, pos)
    return longest


def check(musicxml: str | bytes) -> dict:
    root = safe_fromstring(musicxml)
    parts = root.findall("part")
    checks: list[dict] = []
    counts = []
    for pi, part in enumerate(parts):
        measures = part.findall("measure")
        counts.append(len(measures))
        divisions = 1
        expected: Fraction | None = None
        for mi, m in enumerate(measures):
            for attrs in m.findall("attributes"):
                d = attrs.findtext("divisions")
                if d:
                    divisions = int(d)
                t = attrs.find("time")
                if t is not None and t.findtext("beats") and t.findtext("beat-type"):
                    try:
                        expected = Fraction(int(t.findtext("beats")) * 4, int(t.findtext("beat-type")))
                    except ValueError:  # tempi composti tipo "3+2": non controllati in v1
                        expected = None
            if mi == 0 or mi == len(measures) - 1 or expected is None:
                continue
            found = _measure_length(m, divisions)
            if found != expected:
                checks.append({"code": "BAR_DURATION_MISMATCH", "part": pi, "bar": mi + 1,
                               "expected": float(expected), "found": float(found)})
    if not parts or sum(counts) == 0:
        checks.append({"code": "NO_MEASURES"})
    if len(set(counts)) > 1:
        checks.append({"code": "PART_MEASURE_COUNT_MISMATCH", "counts": counts})
    return {
        "verdict": "suspect" if checks else "ok",
        "checks": checks,
        "parts": [{"index": i, "name": (root.findtext(f"part-list/score-part[@id='{p.get('id')}']/part-name") or ""),
                   "measures": c} for i, (p, c) in enumerate(zip(parts, counts))],
    }
