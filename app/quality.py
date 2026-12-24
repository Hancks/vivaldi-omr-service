"""Controlli di qualità su un MusicXML prodotto da homr (senza dipendenze esterne: solo ElementTree).

Servono al chiamante per decidere se chiedere una seconda lettura con un altro motore: verdetto `ok` oppure `suspect`.
Controlli v1:
- BAR_DURATION_MISMATCH: una battuta interna non dura quanto dice il tempo (es. 3/4 → 3 quarti).
  La prima e l'ultima battuta di ogni parte sono escluse (anacrusi / battuta finale incompleta sono normali).
  Attorno ai ritornelli due battute corte che si completano a vicenda (levare + fine) sono normali.
- PART_MEASURE_COUNT_MISMATCH: le parti non hanno tutte lo stesso numero di battute.
- IRREGULAR_BAR: battuta con un gruppo in più, provato dalle travature (`rhythm`): informazione, non rende sospetti.
- READINGS_DIFFER: battuta letta in due modi nelle due letture della foto (`second_read`): da confrontare col foglio.
- READINGS_DISAGREE: le due letture della pagina non si somigliano. SINGLE_READING: la seconda non è riuscita (informazione).
- NO_MEASURES: nessuna battuta letta.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET  # solo per i tipi
from fractions import Fraction

from defusedxml.ElementTree import fromstring as safe_fromstring

from .rhythm import read_field, read_marks
from .second_read import READINGS_FIELD, is_doubtful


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


def _repeats(measure: ET.Element) -> set[str]:
    return {r.get("direction") or "" for r in measure.iter("repeat")}


def _completed_by_repeat(short: dict[int, tuple[Fraction, Fraction]], measures: list[ET.Element]) -> set[int]:
    """Battute corte che si completano: inizio di una sezione (levare) + fine della stessa col ritornello."""
    marks = [_repeats(m) for m in measures]
    last = len(measures) - 1
    starts = [i for i in short if i == 0 or "forward" in marks[i] or "backward" in marks[i - 1]]
    ends = [i for i in short if i == last or "backward" in marks[i]]
    # «a cavallo» del segno (fine | levare) oppure levare … fine della stessa sezione; almeno un ritornello in mezzo
    return {i for s in starts for e in ends if s != e and (marks[s] | marks[e])
            and short[s][0] + short[e][0] == short[s][1] == short[e][1] for i in (s, e)}


def check(musicxml: str | bytes) -> dict:
    root = safe_fromstring(musicxml)
    irregular = set(read_marks(root).longer)      # più lunghe del tempo ma lette bene: un gruppo in più sul foglio
    parts = root.findall("part")
    checks: list[dict] = []
    counts = []
    for pi, part in enumerate(parts):
        measures = part.findall("measure")
        counts.append(len(measures))
        divisions = 1
        expected: Fraction | None = None
        short: dict[int, tuple[Fraction, Fraction]] = {}
        wrong: list[tuple[int, Fraction, Fraction]] = []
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
            if expected is None:
                continue
            found = _measure_length(m, divisions)
            if 0 < found < expected:
                short[mi] = (found, expected)
            if found != expected and 0 < mi < len(measures) - 1:
                wrong.append((mi, expected, found))
        fine = _completed_by_repeat(short, measures)
        checks += [{"code": "BAR_DURATION_MISMATCH", "part": pi, "bar": mi + 1, "expected": float(e), "found": float(f)}
                   for mi, e, f in wrong if mi not in fine and mi + 1 not in irregular]
    doubtful = sorted({n for p in parts for n, m in enumerate(p.findall("measure"), 1) if is_doubtful(m)})
    checks += [{"code": "READINGS_DIFFER", "bar": n} for n in doubtful]
    readings = read_field(root, READINGS_FIELD)
    if readings == "disagree":
        checks.append({"code": "READINGS_DISAGREE"})
    if not parts or sum(counts) == 0:
        checks.append({"code": "NO_MEASURES"})
    if len(set(counts)) > 1:
        checks.append({"code": "PART_MEASURE_COUNT_MISMATCH", "counts": counts})
    return {
        "verdict": "suspect" if checks else "ok",
        "checks": checks + [{"code": "IRREGULAR_BAR", "bar": n} for n in sorted(irregular)]   # solo informazione
        + ([{"code": "SINGLE_READING"}] if readings == "single" else []),
        "parts": [{"index": i, "name": (root.findtext(f"part-list/score-part[@id='{p.get('id')}']/part-name") or ""),
                   "measures": c} for i, (p, c) in enumerate(zip(parts, counts))],
    }
