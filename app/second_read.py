"""Doppia lettura: la foto com'è e la foto con lo sfondo uniforme + contrasto leggero. Le due si confrontano battuta per battuta.

Provato 2026-12-24 su 6 pagine: nessuna correzione della foto è migliore dell'originale dappertutto, ma gli errori cadono su
battute diverse. Regole concordate con l'utente:
1. coincidono → si tiene;                       2. diverse e solo una torna col tempo → si tiene quella e si segnala (se non si somigliano, solo se le vicine coincidono);
3. diverse e tornano entrambe, o nessuna → resta la prima e si segnala;
4. battuta di sole pause, senza ritornelli né finali, che non torna e che la seconda lettura non vede → si toglie e si segnala quella prima;
5. battute con note, giuste col tempo, viste solo dalla seconda (un rigo in ombra saltato) → si aggiungono e si segnalano;
6. diverse su più di metà pagina → resta la prima lettura intera, con un avviso generale.
"""
from __future__ import annotations

import copy
import math
import xml.etree.ElementTree as ET  # solo per i tipi
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction

from defusedxml.ElementTree import fromstring as safe_fromstring
from PIL import Image

DOUBT = "-doubt"                      # in coda all'id della battuta: letta in due modi diversi
READINGS_FIELD = "omr-readings"       # «disagree» = le due letture della pagina non si somigliano
SAME_PASSAGE = 0.5                    # sotto, non è la stessa musica letta un po' diversa: non si scambia


# ---------------------------------------------------------------- la foto corretta

def staff_unit(gray) -> float | None:
    """Distanza tra due righe del pentagramma in pixel: la coppia «riga nera + spazio bianco» più comune nelle colonne."""
    import cv2
    import numpy as np

    h, w = gray.shape
    size = max(15, min(h, w) // 25) | 1
    ink = cv2.adaptiveThreshold(gray, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, size, 15)
    pairs: Counter = Counter()
    for x in range(0, w, max(1, w // 300)):
        edges = np.flatnonzero(np.diff(ink[:, x].astype(np.int8)))
        if len(edges) < 4:
            continue
        start = 0 if ink[edges[0] + 1, x] else 1           # si parte da un inizio nero
        tops = edges[start::2]
        gaps = np.diff(tops)
        # riga del pentagramma: due distanze uguali di fila
        for a, b in zip(gaps, gaps[1:]):
            if abs(int(a) - int(b)) <= 1 and 5 <= a <= h // 12:
                pairs[int(a)] += 1
    return float(pairs.most_common(1)[0][0]) if pairs else None


def clean(img: Image.Image) -> Image.Image:
    """Ogni punto diviso per lo sfondo che ha intorno (ombre e strisce si schiariscono), poi contrasto leggero."""
    import cv2
    import numpy as np

    gray = np.asarray(img.convert("L"))
    unit = staff_unit(gray) or gray.shape[1] / 160
    k = max(15, int(round(1.8 * unit))) | 1                  # più largo di teste e travature, più stretto delle strisce
    back = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    back = cv2.GaussianBlur(back, (0, 0), k / 6)
    flat = np.minimum(gray.astype(np.float32) / np.maximum(back, 1) * 255, 255)
    return Image.fromarray(np.clip((flat - 25) / 215 * 255, 0, 255).astype("uint8")).convert("RGB")


# ---------------------------------------------------------------- confronto (logica pura)

@dataclass
class Bar:
    el: ET.Element
    notes: tuple                      # (attacco, durata, altezza) in quarti, senza abbellimenti né pause
    length: Fraction
    expected: Fraction | None
    clefs: tuple
    long: bool

    @property
    def fits(self) -> bool:
        return self.expected is not None and (self.length == self.expected or self.long)

    @property
    def pitches(self) -> Counter:
        return Counter(n[2] for n in self.notes)


@dataclass
class Outcome:
    xml: str
    doubts: list[int] = field(default_factory=list)       # battute (da 1) lette in due modi
    replaced: list[int] = field(default_factory=list)     # prese dalla seconda lettura
    dropped: int = 0
    added: list[int] = field(default_factory=list)        # viste solo dalla seconda lettura
    disagree: bool = False


def _bars(part: ET.Element) -> list[Bar]:
    from .quality import _measure_length
    from .rhythm import is_long

    out, divisions, expected, clefs = [], 1, None, {}
    for m in part.findall("measure"):
        notes, now, start = [], Fraction(0), Fraction(0)
        for el in m:
            if el.tag == "attributes":
                divisions = int(el.findtext("divisions") or divisions)
                time = el.find("time")
                if time is not None:
                    try:
                        expected = Fraction(int(time.findtext("beats")) * 4, int(time.findtext("beat-type")))
                    except (TypeError, ValueError):
                        expected = None
                for c in el.findall("clef"):
                    clefs = {**clefs, c.get("number") or "1": (c.findtext("sign"), c.findtext("line"), c.findtext("clef-octave-change"))}
            elif el.tag in ("backup", "forward"):
                step = Fraction(int(el.findtext("duration") or 0), divisions)
                now += step if el.tag == "forward" else -step
            elif el.tag == "note" and el.find("grace") is None:
                duration = Fraction(int(el.findtext("duration") or 0), divisions)
                if el.find("chord") is None:
                    start, now = now, now + duration
                p = el.find("pitch")
                if p is not None:
                    notes.append((start, duration, (p.findtext("octave"), p.findtext("step"), p.findtext("alter") or "0")))
        out.append(Bar(m, tuple(sorted(notes)), _measure_length(m, divisions), expected, tuple(sorted(clefs.items())), is_long(m)))
    return out


def _alike(a: list[Bar], b: list[Bar]) -> float:
    """Quanto due battute (tutte le parti insieme) hanno le stesse note, 0-1."""
    x, y = sum((q.pitches for q in a), Counter()), sum((q.pitches for q in b), Counter())
    size = sum(x.values()) + sum(y.values())
    return 2 * sum((x & y).values()) / size if size else 1.0


def _align(a: list[list[Bar]], b: list[list[Bar]]) -> list[tuple[int | None, int | None]]:
    """Le coppie di battute corrispondenti, in ordine; None = battuta che c'è in una lettura sola."""
    n, m = len(a), len(b)
    best = [[0.0] * (m + 1) for _ in range(n + 1)]
    pair = [[0.0] * m for _ in range(n)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            pair[i][j] = _alike(a[i], b[j]) + 0.1
            best[i][j] = max(pair[i][j] + best[i + 1][j + 1], best[i + 1][j], best[i][j + 1])
    out, i, j = [], 0, 0
    while i < n and j < m:
        if best[i][j] == pair[i][j] + best[i + 1][j + 1]:
            out.append((i, j)); i += 1; j += 1
        elif best[i][j] == best[i + 1][j]:
            out.append((i, None)); i += 1
        else:
            out.append((None, j)); j += 1
    return out + [(k, None) for k in range(i, n)] + [(None, k) for k in range(j, m)]


_KEEP = ("attributes", "print", "barline")


def _swappable(m: ET.Element) -> bool:
    """Chiave e tempo solo all'inizio, stanghette solo ai bordi: il contenuto si può scambiare senza spostarli."""
    kinds = [c.tag for c in m if c.tag not in ("direction", "print")]
    while kinds and kinds[0] in _KEEP:
        kinds.pop(0)
    while kinds and kinds[-1] == "barline":
        kinds.pop()
    return not any(k in _KEEP for k in kinds)


def _swap(old: ET.Element, new: ET.Element) -> None:
    """Le note della seconda lettura dentro la battuta della prima, che tiene chiave, tempo e stanghette."""
    children = list(old)
    music = [k for k, c in enumerate(children) if c.tag not in _KEEP]
    first = music[0] if music else len(children)
    head = [c for c in children[:first]]
    tail = [c for c in children[first:] if c.tag in _KEEP]
    for c in children:
        old.remove(c)
    for c in head + [copy.deepcopy(c) for c in new if c.tag not in _KEEP] + tail:
        old.append(c)


def _same_divisions(*roots: ET.Element) -> None:
    """Porta i file alla stessa unità di durata: così le battute si possono scambiare."""
    values = [int(d.text) for r in roots for d in r.iter("divisions")]
    unit = math.lcm(*values) if values else 1
    for r in roots:
        for part in r.findall("part"):
            now = 1
            for m in part.findall("measure"):
                for el in m.iter():
                    if el.tag == "divisions":
                        now, el.text = int(el.text), str(unit)
                    elif el.tag in ("duration", "offset") and el.text:
                        el.text = str(int(el.text) * unit // now)


def is_doubtful(measure: ET.Element) -> bool:
    return (measure.get("id") or "").endswith(DOUBT)


def write_doubts(root: ET.Element, bars: set[int], disagree: bool) -> None:
    """Segna le battute (da 1) nel MusicXML. L'id viaggia con la battuta se le pagine si uniscono."""
    from .rhythm import set_field

    for part in root.findall("part"):
        for n, m in enumerate(part.findall("measure"), 1):
            if n in bars and not is_doubtful(m):
                m.set("id", (m.get("id") or f"omr-{part.get('id')}-{n}") + DOUBT)
    set_field(root, READINGS_FIELD, "disagree" if disagree else None)


def _anchored(links: list[tuple[int | None, int | None]], k: int, a: list, b: list) -> bool:
    """La coppia k è per forza la stessa battuta del foglio: le vicine coincidono da tutte e due i lati, senza battute in più
    o in meno in mezzo. Le pause uguali non bastano (si somigliano tutte): si cerca fino a una battuta con note.
    Dopo l'ultima battuta della prima lettura vale anche un seguito visto solo dalla seconda (rigo saltato)."""
    def side(step: int) -> bool:
        n = k + step
        while 0 <= n < len(links):
            i, j = links[n]
            if i is None:
                return step > 0 and all(x is None for x, _ in links[n:]) and any(y.notes for _, q in links[n:] for y in b[q])
            if j is None or any(x.notes != y.notes for x, y in zip(a[i], b[j])):
                return False
            if any(x.notes for x in a[i]):
                return True
            n += step
        return False
    return side(-1) and side(1)


def compare(first: str, second: str) -> Outcome:
    """La prima lettura corretta e segnata con la seconda."""
    one, two = safe_fromstring(first), safe_fromstring(second)
    parts, others = one.findall("part"), two.findall("part")

    def whole_page() -> Outcome:                       # niente scelte: resta la prima, con l'avviso
        root = safe_fromstring(first)
        write_doubts(root, set(), True)
        return Outcome(ET.tostring(root, encoding="unicode", xml_declaration=True), disagree=True)

    if len(parts) != len(others) or not parts:
        return whole_page()
    _same_divisions(one, two)
    a, b = list(zip(*map(_bars, parts))), list(zip(*map(_bars, others)))     # [battuta][parte]
    if any(len(p.findall("measure")) != len(a) for p in parts):               # parti disuguali: è già segnalato altrove
        return whole_page()
    links = _align(a, b)
    different = sum(i is None or j is None or any(x.notes != y.notes for x, y in zip(a[i], b[j])) for i, j in links)
    if 2 * different > len(links):
        return whole_page()

    doubt: set[int] = set()                            # indici nella prima lettura, da 0
    drop: list[int] = []
    out = Outcome("")
    last = -1
    only: dict[int, list[int]] = {}                    # dopo quale battuta della prima → battute viste solo dalla seconda
    for k, (i, j) in enumerate(links):
        if i is None:
            only.setdefault(last, []).append(j)
            continue
        last = i
        if j is None:
            signs = any(x.el.find(f"barline/{t}") is not None for x in a[i] for t in ("repeat", "ending"))
            rests = all(x.length > 0 and not x.notes and x.el.find("note/grace") is None for x in a[i])
            if rests and not signs and 0 < i < len(a) - 1 and all(x.expected and not x.fits for x in a[i]):
                drop.append(i)
                doubt.add(i - 1)
            else:
                doubt.add(i)
            continue
        for x, y in zip(a[i], b[j]):
            if x.notes == y.notes:
                continue
            doubt.add(i)
            y.expected = x.expected                    # comanda il tempo della prima lettura
            edge = i == j == 0 or (i == len(a) - 1 and j == len(b) - 1)      # levare e battuta finale: più corte per natura
            if (not x.fits and y.fits and not edge and x.clefs == y.clefs and (_alike([x], [y]) >= SAME_PASSAGE or _anchored(links, k, a, b))
                    and _swappable(x.el) and _swappable(y.el)):
                _swap(x.el, y.el)
                x.el.attrib.pop("id", None)
                if y.long:
                    x.el.set("id", y.el.get("id"))     # il numero lo riscrive write_marks
                out.replaced.append(i)
    for i in drop:
        for p, part in enumerate(parts):
            bar, after = a[i][p].el, a[i + 1][p].el
            for k, c in enumerate(c for c in list(bar) if c.tag == "attributes"):     # il cambio di chiave resta
                after.insert(k, c)
            part.remove(bar)
    new: list[ET.Element] = []                         # nella prima parte: servono solo i numeri
    for i, run in only.items():
        if not any(x.notes for j in run for x in b[j]):
            continue
        near = max(i, 0)
        for j in run:
            for x, y in zip(a[near], b[j]):
                y.expected = x.expected
        same_clef = all(x.clefs == y.clefs for j in run for x, y in zip(a[near], b[j]))
        if i < 0 or i in drop or not same_clef or not all(y.fits and _swappable(y.el) for j in run for y in b[j]):
            doubt.add(near)                            # non si sa: si segnala lì accanto
            continue
        for p, part in enumerate(parts):
            before = a[i][p].el
            if i == len(a) - 1:                        # non è più l'ultima: la doppia stanghetta finale va via
                for c in [c for c in before.findall("barline") if c.find("repeat") is None and c.find("ending") is None]:
                    before.remove(c)
            at = list(part).index(before) + 1
            for k, j in enumerate(run):
                bar = copy.deepcopy(b[j][p].el)
                for c in [c for c in bar if c.tag in ("attributes", "print")]:
                    bar.remove(c)
                part.insert(at + k, bar)
                if p == 0:
                    new.append(bar)
    gone = set(drop)
    order = {id(m): n for n, m in enumerate(parts[0].findall("measure"), 1)}
    number = {i: order[id(a[i][0].el)] for i in range(len(a)) if i not in gone}
    for part in parts:
        for n, m in enumerate(part.findall("measure"), 1):
            m.set("number", str(n))
    from . import rhythm
    marks = rhythm.read_marks(one)
    rhythm.write_marks(one, None, marks.length, examined=marks.examined)
    while any(i in gone for i in doubt):               # due battute tolte di fila: il segno va alla prima rimasta
        doubt = {i - 1 if i in gone else i for i in doubt}
    out.added = [order[id(m)] for m in new]
    out.doubts, out.replaced = sorted({number[i] for i in doubt} | set(out.added)), sorted({number[i] for i in out.replaced})
    out.dropped = len(drop)
    write_doubts(one, set(out.doubts), False)
    out.xml = ET.tostring(one, encoding="unicode", xml_declaration=True)
    return out
