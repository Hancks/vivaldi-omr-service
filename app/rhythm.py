"""Gruppi irregolari (quintine, sestine, settimine) riconosciuti dalle travature disegnate sul foglio.

homr conosce solo valori normali e terzine: una sestina senza numero diventa sei semicrome normali, la battuta «dura»
troppo e anche il tempo viene stimato male (3/4 letto 4/4, caso reale 2026-12-23, Bozza p.4).
Qui, PRIMA che homr scriva il MusicXML, si guarda sul rigo raddrizzato dove comincia e finisce ogni travatura doppia e si
divide la battuta in gruppi da un quarto. Cambia solo la DURATA delle note: mai tolte, aggiunte o spostate.

Un gruppo si applica solo se la divisione non taglia nessuna travatura e:
- la battuta deve durare N quarti → è la più semplice con le travature a prova, oppure l'unica possibile (almeno due gruppi);
- la battuta ha un gruppo in più → solo se ogni gruppo ha la sua travatura; resta più lunga ed è segnalata.
Nel dubbio la lettura resta com'è. Serve un tempo in quarti o metà SCRITTO sul foglio (o ereditato dalla pagina prima):
senza, 3/4 a sestine e 9/8 sono indistinguibili.

homr su disco non viene modificato: `install()` avvolge le sue funzioni in memoria, come `staff_links`.
"""
from __future__ import annotations

import itertools
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from typing import NamedTuple

IRREGULAR = (Fraction(5, 4), Fraction(3, 2), Fraction(7, 4))   # quarti scritti in un gruppo che ne dura uno
NEAR = 1.6                # interlinee tra una nota e la sua travatura
MIN_VOTES = 3             # battute provate dalle travature per fissare il tempo
MARK_FIELD = "omr-rhythm"            # «ritmo già esaminato»: l'app non ripropone i gruppi
LONG_ID = "omr-long-"                # inizio dell'id di una <measure> davvero più lunga del tempo: il segno viaggia con la battuta
LENGTH_FIELD = "omr-bar-length"      # durata della battuta in quarti (serve alla pagina dopo)

_PLAIN = re.compile(r"(note|rest)_(\d+)(\.*)$")


# ---------------------------------------------------------------- travature

@dataclass
class Beam:
    x0: float
    x1: float


def find_beams(image, unit: float) -> list[Beam]:
    """Travature doppie (o più) di un rigo raddrizzato: fasce spesse, dritte, con almeno due gambi dallo stesso lato.
    Righe, legature e forcelle sono sottili e non passano."""
    import cv2
    import numpy as np

    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    background = cv2.medianBlur(gray, 2 * int(2 * unit) + 1).astype(np.float32)
    ratio = gray.astype(np.float32) / np.maximum(background, 1)
    height, width = ratio.shape
    dark, soft = (ratio < 0.55).astype(np.uint8), ratio < 0.72
    column = lambda size: np.ones((max(1, int(round(size * unit))), 1), np.uint8)  # noqa: E731
    band = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, column(0.45))   # le due travature diventano una fascia sola
    core = cv2.erode(band, column(0.75))
    length, found = int(round(1.3 * unit)), np.zeros_like(core)
    for slope in np.linspace(-0.7, 0.7, 15):
        half = int(abs(slope) * length / 2) + 1
        kernel = np.zeros((2 * half + 1, length), np.uint8)
        for x in range(length):
            kernel[int(round(half + slope * (x - (length - 1) / 2))), x] = 1
        found |= cv2.morphologyEx(core, cv2.MORPH_OPEN, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(found, column(0.75)), connectivity=8)
    beams = []
    for i in range(1, count):
        x, y, w, h, _ = stats[i]
        if w < 1.5 * unit:
            continue
        mask = labels[y:y + h, x:x + w] == i
        cols = np.arange(x, x + w)
        top, bottom = y + mask.argmax(0), y + h - 1 - mask[::-1].argmax(0)
        middle, thickness = (top + bottom) / 2, float(np.median(bottom - top))
        line = np.polyfit(cols, middle, 1)
        for _ in range(3):
            error = np.abs(np.polyval(line, cols) - middle)
            keep = error <= np.percentile(error, 80)
            line = np.polyfit(cols[keep], middle[keep], 1)
        if thickness > 2.6 * unit or np.median(np.abs(np.polyval(line, cols) - middle)) > 0.3 * unit:
            continue

        def stems(side: int) -> int:
            hits = []
            for c in range(max(0, int(x - 0.4 * unit)), min(width, int(x + w + 0.4 * unit))):
                start = np.polyval(line, c) + side * (thickness / 2 + 0.25 * unit)
                rows = np.arange(int(start), int(start + side * 1.7 * unit), side)
                rows = rows[(rows >= 0) & (rows < height)]
                hits.append(len(rows) > 1.2 * unit and soft[rows, c].mean() > 0.9)
            runs, size = 0, 0
            for hit in [*hits, False]:
                if hit:
                    size += 1
                elif size:
                    runs, size = runs + (size <= 0.7 * unit), 0
            return runs

        def reach(start: int, step: int) -> int:
            """La travatura esterna prosegue da sola fino a una croma (♬♬♪): si segue finché resta spessa."""
            best = start
            for side in (-1, 1):
                offset, c, gap = side * (thickness / 2 - 0.25 * unit), start, 0
                while 0 <= c < width and gap <= 0.2 * unit:
                    y0 = np.polyval(line, c) + offset
                    rows = np.arange(int(round(y0 - 0.6 * unit)), int(round(y0 + 0.6 * unit)) + 1)
                    rows = rows[(rows >= 0) & (rows < height)]
                    run = size = 0
                    for v in dark[rows, c]:
                        size = size + 1 if v else 0
                        run = max(run, size)
                    if run >= 0.3 * unit:
                        gap = 0
                        best = max(best, c) if step > 0 else min(best, c)
                    else:
                        gap += 1
                    c += step
            return best

        if max(stems(-1), stems(1)) >= (1 if w >= 5 * unit else 2):      # fascia lunga: basta un gambo (foto sbiadite)
            beams.append(Beam(float(reach(x, -1)), float(reach(x + w - 1, 1))))
    merged: list[Beam] = []                 # i pezzi di una travatura interrotta, prolungati, si sovrappongono
    for b in sorted(beams, key=lambda b: b.x0):
        last = merged[-1] if merged else None
        if last and 2 * (min(last.x1, b.x1) - b.x0) > min(last.x1 - last.x0, b.x1 - b.x0):
            last.x1 = max(last.x1, b.x1)
        else:
            merged.append(b)
    return merged


# ---------------------------------------------------------------- divisione in gruppi (logica pura)

@dataclass
class Event:
    """Una nota (o accordo, o pausa) della battuta: durata letta e durata senza terzina, in quarti."""
    raw: Fraction
    plain: Fraction
    x: float | None = None
    row: int = -1
    rest: bool = False
    symbols: list = field(default_factory=list, repr=False)


@dataclass(frozen=True)
class Group:
    start: int
    end: int              # escluso
    ratio: tuple[int, int] | None     # None = quarti normali
    beats: Fraction


def drop_impossible(events: list[Event]) -> None:
    """Le note vanno da sinistra a destra: una posizione che torna indietro è sbagliata e non si usa come prova."""
    for row in {e.row for e in events}:
        line = [e for e in events if e.row == row and e.x is not None]
        best: list[tuple[int, int | None]] = []            # sequenza crescente più lunga
        for i, e in enumerate(line):
            size, back = max(((best[j][0] + 1, j) for j in range(i) if line[j].x < e.x), default=(1, None))
            best.append((size, back))
        i = max(range(len(line)), key=lambda k: best[k][0], default=None)
        keep = set()
        while i is not None:
            keep.add(i)
            i = best[i][1]
        for k, e in enumerate(line):
            if k not in keep:
                e.x = None


def _beam_of(e: Event, beams: dict[int, list[Beam]], unit: float) -> int | None:
    """La travatura della nota: quella che la contiene, o la più vicina (homr dà la posizione a scatti di 1-2 interlinee).
    Una pausa appartiene solo alla travatura che la contiene. Se due travature si sovrappongono, la nota è di quella che
    comincia o finisce più vicino a lei: una travatura va da nota a nota."""
    if e.x is None:
        return None
    best = min(((max(b.x0 - e.x, e.x - b.x1, 0.0), min(abs(b.x0 - e.x), abs(b.x1 - e.x)), i) for i, b in enumerate(beams.get(e.row, []))), default=None)
    return best[2] if best and best[0] <= (0.0 if e.rest else NEAR * unit) else None


def _cuts(events: list[Event], beams: dict[int, list[Beam]], unit: float) -> list[bool]:
    """Dove si può dividere: mai tra due note della stessa travatura."""
    owner = [_beam_of(e, beams, unit) for e in events]
    last = {(e.row, o): i for i, (e, o) in enumerate(zip(events, owner)) if o is not None}
    out, until = [True], 0
    for i, (e, o) in enumerate(zip(events, owner)):
        until = max(until, last.get((e.row, o), 0))
        out.append(i >= until)
    return out


def _supported(events: list[Event], beams: dict[int, list[Beam]], unit: float) -> bool:
    """Una travatura sua, che copre almeno metà delle note del gruppo."""
    owners = Counter((e.row, o) for e in events if (o := _beam_of(e, beams, unit)) is not None)
    return bool(owners) and 2 * owners.most_common(1)[0][1] >= len(events)


def divisions(events: list[Event], beams: dict[int, list[Beam]], unit: float, limit: int = 64) -> list[list[Group]]:
    """Tutti i modi di dividere la battuta in quarti normali e gruppi irregolari da un quarto senza tagliare travature."""
    n, cuts = len(events), _cuts(events, beams, unit)
    out: list[list[Group]] = []

    def walk(start: int, groups: list[Group]) -> None:
        if len(out) >= limit:
            return
        if start == n:
            out.append(groups)
            return
        raw = plain = Fraction(0)
        regular = False
        for end in range(start + 1, n + 1):
            e = events[end - 1]
            raw, plain = raw + e.raw, plain + e.plain
            if not cuts[end]:
                continue
            if raw.denominator == 1 and not regular:        # il più corto: i successivi sono la somma di più gruppi
                regular = True
                walk(end, [*groups, Group(start, end, None, raw)])
            chunk = events[start:end]
            same_kind = len({c.raw / c.plain for c in chunk}) == 1
            if raw != 1 and same_kind and plain in IRREGULAR and len(chunk) >= 3:
                walk(end, [*groups, Group(start, end, _ratio(chunk, plain), Fraction(1))])
            if plain > 2 and regular:
                break

    walk(0, [])
    return out


def total(groups: list[Group]) -> Fraction:
    return sum((g.beats for g in groups), Fraction(0))


def _ratio(chunk: list[Event], plain: Fraction) -> tuple[int, int]:
    """Il numero stampato: tre crome = 3:2, sei semicrome = 6:4."""
    if plain == Fraction(3, 2) and min(e.plain for e in chunk) >= Fraction(1, 2):
        return 3, 2
    return int(plain * 4), 4


def _is_six(g: Group) -> bool:
    return g.ratio is not None and 2 * g.ratio[0] == 3 * g.ratio[1]


def _shifted(groups: list[Group]) -> bool:
    return any(a.ratio and b.ratio and {a.ratio[0], b.ratio[0]} == {5, 7} for a, b in zip(groups, groups[1:]))


def _proved(groups: list[Group], events: list[Event], beams, unit: float) -> bool:
    """Ogni gruppo di più note ha la sua travatura (anche quelli normali: un buco nelle prove non prova niente).
    Settimina accanto a quintina = quasi sempre due sestine con una nota data al gruppo sbagliato: non è una prova."""
    if _shifted(groups):
        return False
    return all(_supported(events[g.start:g.end], beams, unit) for g in groups if g.ratio or g.end - g.start > 2)


def _uniform(groups: list[Group], events: list[Event], beams, unit: float) -> bool:
    """Tutti gruppi irregolari dello stesso tipo, almeno metà con la loro travatura: l'altra metà segue."""
    seen = sum(_supported(events[g.start:g.end], beams, unit) for g in groups)
    return all(g.ratio for g in groups) and len({Fraction(*g.ratio) for g in groups}) == 1 and 2 * seen >= len(groups)


def plausible(found: list[list[Group]], events: list[Event], beams: dict[int, list[Beam]], unit: float) -> list[list[Group]]:
    """Le divisioni più semplici tra quelle possibili (più di una = resta il dubbio):
    1. nessuna travatura da un quarto e mezzo dentro quarti «normali» (due sestine contate come tre quarti);
    2. meno tipi di gruppo diversi (6+6, non 7+5 con la pausa dalla parte sbagliata);
    3. meno durate cambiate rispetto alla lettura;
    4. meno quintine e settimine (6+6+7, non 7+5+7)."""
    owner = [_beam_of(e, beams, unit) for e in events]

    def rank(groups: list[Group]) -> tuple[int, ...]:
        astride, kinds = 0, set()
        for g in groups:
            chunk = events[g.start:g.end]
            if len(chunk) > 2:
                kinds.add(Fraction(*g.ratio) if g.ratio else Fraction(3, 2) if chunk[0].raw != chunk[0].plain else None)
            if g.ratio is None:
                lengths: Counter = Counter()
                for e, o in zip(chunk, owner[g.start:g.end]):
                    if o is not None:
                        lengths[(e.row, o)] += e.raw
                astride += sum(v > 1 and v.denominator != 1 for v in lengths.values())
        return (astride, len(kinds), sum(g.ratio is not None for g in groups),
                sum(g.ratio is not None and not _is_six(g) for g in groups))

    ranks = [rank(g) for g in found]
    return [g for g, r in zip(found, ranks) if r == min(ranks)]


@dataclass
class Bar:
    events: list[Event]
    ok: bool = True               # una voce sola: si può dividere
    pitched: bool = False         # ha almeno una nota (serve a ritrovarla nel MusicXML)


def decide(bars: list[Bar], beams: dict[int, list[Beam]], unit: float,
           known: Fraction | None = None) -> tuple[Fraction | None, dict[int, list[Group]], list[int]]:
    """(durata della battuta in quarti, gruppi per battuta, battute davvero più lunghe).

    `known` = durata già stabilita (pagina prima). Altrimenti la fissano le battute con una divisione sola provata."""
    for b in bars:
        drop_impossible(b.events)
    options = {i: divisions(b.events, beams, unit) for i, b in enumerate(bars) if b.ok and b.events}
    length = known
    if length is None:
        votes: Counter = Counter()
        for i, found in options.items():
            best = plausible(found, bars[i].events, beams, unit)
            plain_reading = any(all(g.ratio is None for g in groups) for groups in found)
            if any(g.ratio for groups in best for g in groups) and plain_reading:
                continue                  # la battuta torna anche letta normale (12 semicrome = 3/4 o 2/4 a sestine): non prova il tempo
            if len(best) == 1 and _proved(best[0], bars[i].events, beams, unit):
                votes[total(best[0])] += 1
        if not votes:
            return None, {}, []
        length, best = votes.most_common(1)[0]
        if best < MIN_VOTES or best * 3 < sum(votes.values()) * 2:
            return None, {}, []
    changed: dict[int, list[Group]] = {}
    longer: list[int] = []
    for i, found in options.items():
        raw = sum((e.raw for e in bars[i].events), Fraction(0))
        if raw == length:
            continue
        events = bars[i].events
        fitting = [g for g in found if total(g) == length]
        best = plausible(fitting or found, events, beams, unit)
        if len(best) != 1 or not any(g.ratio for g in best[0]):
            continue
        proof = _proved(best[0], events, beams, unit) or _uniform(best[0], events, beams, unit)
        # senza travature doppie (terzine di crome): almeno due gruppi. Uno solo può essere ♪♬ letto ♪♪♪: resta segnalato
        alone = known is None and not _shifted(best[0]) and len(fitting) == 1 and sum(g.ratio is not None for g in best[0]) >= 2
        if fitting and (proof or alone):
            changed[i] = best[0]
        elif (not fitting and raw > length and total(best[0]) > length and _proved(best[0], events, beams, unit)
              # sestine e quarti normali mescolati: quasi sempre una travatura non vista, non una battuta più lunga
              and not any(g.ratio is None and g.end - g.start > 2 for g in best[0])):
            changed[i] = best[0]
            longer.append(i)
    # Pagina quasi tutta a sestine: dove le travature non si vedono, vale l'unica divisione in sole sestine che torna giusta.
    sixes = sum(all(_is_six(g) for g in groups) for groups in changed.values())
    if 3 * sixes >= 2 * len(options) and sixes >= MIN_VOTES:
        for i, found in options.items():
            events = bars[i].events
            if i in changed or sum((e.raw for e in events), Fraction(0)) == length:
                continue
            only = [g for g in found if total(g) == length and all(_is_six(x) for x in g)]
            if len(only) == 1 and any(_supported(events[g.start:g.end], beams, unit) for g in only[0]):
                changed[i] = only[0]
    if known is not None:                 # tempo ereditato: vale solo se la pagina lo conferma
        same = sum(sum((e.raw for e in b.events), Fraction(0)) == length for b in bars if b.ok and b.events)
        if 2 * (same + len(changed)) <= len(options):
            return None, {}, []
    return length, changed, longer


# ---------------------------------------------------------------- aggancio a homr

_page: dict = {"rows": {}, "unit": 10.0, "known": None, "result": None, "signed": False}


def _split_voice(voice) -> list[Bar]:
    """Le battute della voce, con le note che attaccano insieme in un solo evento."""
    bars, group, chord = [Bar([])], [], False

    def close() -> None:
        nonlocal group
        bars[-1].pitched |= any(s.rhythm.startswith("note") for s in group)
        timed = [s for s in group if s.rhythm.startswith(("note", "rest")) and "G" not in s.rhythm]
        if timed:
            first = timed[0]
            match = _PLAIN.match(first.rhythm)
            alone = len({s.rhythm.split("_", 1)[1] for s in timed}) == 1 and all("lower" not in s.position for s in timed)
            if not match or match[2] == "0" or not alone:
                bars[-1].ok = False
            else:
                x, row = getattr(first, "_seen", (None, -1))
                raw = first.get_duration().fraction * 4
                plain = first.remove_tuplet().get_duration().fraction * 4
                bars[-1].events.append(Event(raw, plain, x, row, first.rhythm.startswith("rest"), timed))
        group = []

    for s in voice:
        if s.rhythm == "chord":
            chord = True
            continue
        if not chord:
            close()
        chord = False
        if "barline" in s.rhythm or "repeat" in s.rhythm or s.rhythm.startswith("timeSignature"):
            close()
            if bars[-1].events or not bars[-1].ok or bars[-1].pitched:
                bars.append(Bar([]))
        else:
            group.append(s)
    close()
    return [b for b in bars if b.events or not b.ok or b.pitched]


def _apply(groups: list[Group], events: list[Event]) -> None:
    from homr.transformer.vocabulary import SymbolDuration

    ready = []                    # prima si calcola tutto, poi si scrive: mai un gruppo a metà
    for g in groups:
        if g.ratio is None:
            continue
        actual, normal = g.ratio
        token = object()
        for e in events[g.start:g.end]:
            for s in e.symbols:
                plain = s.remove_tuplet()
                base = plain.get_duration()
                kind, value, dots = _PLAIN.match(plain.rhythm).groups()
                duration = SymbolDuration(base.base_duration, base.dots, actual, normal, base.kern)
                duration.actual_notes, duration.normal_notes = actual, normal   # 6:4 e non 3:2: sul foglio è un gruppo solo
                ready.append((s, f"{kind}_{int(value) * actual // normal}{dots}", duration, token))
    for s, rhythm, duration, token in ready:
        s.rhythm, s._duration, s._group = rhythm, duration, token


def rewrite(voices: list) -> dict | None:
    """Applica i gruppi alle voci lette da homr. Ritorna cosa è stato deciso (None = pagina non esaminabile)."""
    _page["signed"] = any(s.rhythm.startswith("timeSignature") for v in voices for s in v)
    signatures = {s.rhythm.split("/")[1] for v in voices for s in v if s.rhythm.startswith("timeSignature/")}
    known = _page["known"] if not signatures else None
    if len(signatures) > 1 or (signatures and not signatures <= {"2", "4"}) or (not signatures and known is None):
        return None
    for v in voices:                      # il tempo cambia nella pagina: non c'è una durata sola
        kinds = [s.rhythm.startswith("timeSignature/") for s in v if s.rhythm.startswith(("timeSignature/", "note", "rest"))]
        if any(kinds[1:]):
            return None
    split = [_split_voice(v) for v in voices]
    flat = [b for bars in split for b in bars]
    length, changed, longer = decide(flat, _page["rows"], _page["unit"], known)
    if length is None:
        return None
    for i, groups in changed.items():
        _apply(groups, flat[i].events)
    where, offset = [], 0         # per ogni voce: quali battute CON NOTE (da 1) sono più lunghe, e quante sono
    for bars in split:
        order = [i for i, b in enumerate(bars) if b.pitched]
        where.append(([order.index(i - offset) + 1 for i in longer if i - offset in order], len(order)))
        offset += len(bars)
    return {"length": str(length), "changed": len(changed), "longer": where}


def long_measures(root, where: list[tuple[list[int], int]]) -> list[int]:
    """Numeri (da 1) delle battute lunghe nel MusicXML. Una battuta è lunga solo se lo è in TUTTE le parti che suonano:
    se le altre durano il giusto è un errore di lettura e deve restare segnalata."""
    from .quality import _measure_length

    parts = [p.findall("measure") for p in root.findall("part")]
    if len(parts) != len(where):
        return []
    sounding, lengths = [], []
    for measures in parts:
        divisions, own = 1, []
        for m in measures:
            for d in m.findall("attributes/divisions"):
                divisions = int(d.text or divisions)
            own.append(_measure_length(m, divisions))
        lengths.append(own)
        sounding.append([n for n, m in enumerate(measures) if m.find("note/pitch") is not None])
    out = set()
    for k, (ordinals, count) in enumerate(where):
        if count != len(sounding[k]):
            continue                      # le battute non si corrispondono: meglio nessun segno che uno sbagliato
        for n in (sounding[k][o - 1] for o in ordinals):
            if all(own[n] == lengths[k][n] for own, notes in zip(lengths, sounding) if n in notes):
                out.add(n + 1)
    return sorted(out)


def install() -> None:
    """Nel processo di lavoro, una volta sola (idempotente)."""
    import homr.main as hm
    import homr.music_xml_generator as gen
    import homr.staff_parsing as sp

    if getattr(hm.parse_staffs, "_rhythm", False):
        return
    prepare, read_staff, read_page = sp.prepare_staff_image, sp.parse_staff_image, hm.parse_staffs
    mark_run = gen.TupletParser._mark_run
    last: dict = {}

    def prepare_staff_image(*args, **kwargs):
        out = prepare(*args, **kwargs)
        last["image"], last["unit"] = out[0], float(out[1].average_unit_size)
        return out

    def parse_staff_image(*args, **kwargs):
        last.clear()
        symbols = read_staff(*args, **kwargs)
        try:
            if "image" in last:
                row = len(_page["rows"])
                _page["rows"][row] = find_beams(last["image"], last["unit"])
                _page["unit"] = last["unit"]
                for s in symbols:
                    center = sp._get_symbol_center(s)
                    s._seen = (center[0] if center else None, row)
        except Exception as e:  # noqa: BLE001 — un aiuto in più: se fallisce vale la lettura di homr
            print(f"rhythm: travature non lette: {type(e).__name__}: {e}", file=sys.stderr)
        return symbols

    def parse_staffs(*args, **kwargs):
        _page["rows"] = {}
        voices = read_page(*args, **kwargs)
        try:
            _page["result"] = rewrite(voices)
        except Exception as e:  # noqa: BLE001
            print(f"rhythm: gruppi non esaminati: {type(e).__name__}: {e}", file=sys.stderr)
        return voices

    def _mark_run(groups, position, run):
        """homr chiuderebbe una sestina dopo tre note: i gruppi trovati qui si chiudono alla loro ultima nota."""
        def token(item):
            return next((t for s in groups[item[0]].symbols if (t := getattr(s, "_group", None))), None)

        for own, block in itertools.groupby(run, token):
            items = list(block)
            if own is None:
                mark_run(groups, position, items)
            elif len(items) == 1:
                groups[items[0][0]].tuplet_marks[position] = "start_stop"
            else:
                groups[items[0][0]].tuplet_marks[position] = "start"
                groups[items[-1][0]].tuplet_marks[position] = "stop"

    parse_staffs._rhythm = True
    sp.prepare_staff_image, sp.parse_staff_image, hm.parse_staffs = prepare_staff_image, parse_staff_image, parse_staffs
    gen.TupletParser._mark_run = staticmethod(_mark_run)


def begin(known: str | None) -> None:
    """Prima di ogni pagina. `known` = durata della battuta stabilita dalla pagina precedente."""
    _page.update(rows={}, result=None, signed=False, known=Fraction(known) if known else None)


def result() -> dict | None:
    return _page["result"]


def new_time() -> bool:
    """La pagina scrive un tempo suo: quello della pagina prima non vale più, nemmeno per le successive."""
    return _page["signed"]


# ---------------------------------------------------------------- segni nel MusicXML

def set_field(root, name: str, text: str | None) -> None:
    """Un campo in <miscellaneous>; None o vuoto = tolto."""
    import xml.etree.ElementTree as ET

    ident = root.find("identification")
    if ident is None:
        ident = ET.Element("identification")
        after = [k for k, c in enumerate(root) if c.tag in ("work", "movement-number", "movement-title")]
        root.insert(max(after, default=-1) + 1, ident)
    misc = ident.find("miscellaneous")
    if misc is None:
        misc = ET.SubElement(ident, "miscellaneous")
    for old in [f for f in misc if f.get("name") == name]:
        misc.remove(old)
    if text:
        ET.SubElement(misc, "miscellaneous-field", {"name": name}).text = text


def read_field(root, name: str) -> str | None:
    return next((f.text for f in root.findall("identification/miscellaneous/miscellaneous-field") if f.get("name") == name), None)


def write_marks(root, longer: list[int] | None, length: str | None, examined: bool = True) -> None:
    """`longer` = numeri d'ordine delle battute, da 1, uguali in tutte le parti. None = restano i segni che ci sono (pagine
    unite), con gli id rinumerati."""
    from .second_read import DOUBT, is_doubtful

    for part in root.findall("part"):
        for n, m in enumerate(part.findall("measure"), 1):
            tail = DOUBT if is_doubtful(m) else ""
            if is_long(m) if longer is None else n in longer:
                m.set("id", f"{LONG_ID}{part.get('id')}-{n}{tail}")
            elif tail:
                m.set("id", f"omr-{part.get('id')}-{n}{tail}")
    set_field(root, MARK_FIELD, "beams" if examined else None)
    set_field(root, LENGTH_FIELD, length)


class Marks(NamedTuple):
    examined: bool
    longer: list[int]           # numeri di battuta, da 1
    length: str | None          # durata della battuta in quarti


def is_long(measure) -> bool:
    return (measure.get("id") or "").startswith(LONG_ID)


def read_marks(root) -> Marks:
    fields = {f.get("name"): f.text or "" for f in root.findall("identification/miscellaneous/miscellaneous-field")}
    longer = {n for p in root.findall("part") for n, m in enumerate(p.findall("measure"), 1) if is_long(m)}
    return Marks(MARK_FIELD in fields, sorted(longer), fields.get(LENGTH_FIELD))
