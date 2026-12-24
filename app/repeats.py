"""Ritornelli e volte (1ª, 2ª) nel MusicXML di homr, rimessi in ordine.

homr chiude ogni volta con una battuta VUOTA (né note né pause) che porta solo il segno, e numera le volte 1-2-3-4-5.
Qui: il segno va sulla battuta vicina e quella vuota sparisce; il ritornello d'inizio sta a sinistra; le volte si contano
1, 2 a ogni ritornello. Una battuta con anche solo una pausa non si tocca mai.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET


def _barline(m: ET.Element, side: str) -> ET.Element:
    found = next((b for b in m.findall("barline") if (b.get("location") or "right") == side), None)
    if found is None:
        found = ET.Element("barline", {"location": side})
        if side == "left":
            m.insert(next((k for k, c in enumerate(m) if c.tag != "print"), len(m)), found)
        else:
            m.append(found)
    return found


def _add(m: ET.Element, side: str, sign: ET.Element) -> None:
    b = _barline(m, side)
    for old in b.findall(sign.tag):
        b.remove(old)
    b.append(sign)
    order = ("bar-style", "ending", "repeat")          # l'ordine voluto dal formato
    b[:] = sorted(b, key=lambda c: order.index(c.tag) if c.tag in order else 0)


def _signs(m: ET.Element) -> list[tuple[ET.Element, ET.Element]]:
    return [(b, s) for b in m.findall("barline") for s in list(b) if s.tag in ("repeat", "ending")]


def _empty(m: ET.Element) -> bool:
    return m.find("note") is None and m.find("forward") is None


def _prune(m: ET.Element) -> None:
    for b in m.findall("barline"):
        if len(b) == 0:
            m.remove(b)


def _drop_empty(parts: list[list[ET.Element]], part_nodes: list[ET.Element]) -> None:
    for i in range(len(parts[0]) - 1, -1, -1):
        if len(parts[0]) < 2 or not all(_empty(p[i]) for p in parts):
            continue
        for p, node in zip(parts, part_nodes):
            m, before, after = p[i], p[i - 1] if i else None, p[i + 1] if i + 1 < len(p) else None
            for _, s in _signs(m):
                opens = s.get("direction") == "forward" or s.get("type") == "start"
                target = after if opens else before
                if target is not None:
                    _add(target, "left" if opens else "right", s)
            if after is not None:
                for k, c in enumerate([c for c in m if c.tag in ("print", "attributes")]):
                    after.insert(k, c)
            node.remove(m)
            del p[i]


def _forward_left(measures: list[ET.Element]) -> None:
    """Il ritornello d'inizio: prima delle note è di questa battuta, dopo le note è della seguente."""
    for i, m in enumerate(measures):
        kinds = list(m)
        first = next((k for k, c in enumerate(kinds) if c.tag == "note"), len(kinds))
        for b, s in _signs(m):
            if s.get("direction") != "forward" or b.get("location") == "left":
                continue
            target = m if kinds.index(b) < first else measures[i + 1] if i + 1 < len(measures) else None
            if target is not None:
                b.remove(s)
                _add(target, "left", s)
        _prune(m)


def _number_endings(measures: list[ET.Element]) -> None:
    """Ogni volta va dal suo inizio alla sua fine. La 1ª finisce col ritornello; la 2ª viene subito dopo un ritornello."""
    def has(m: ET.Element, kind: str) -> bool:
        return any(s.get("type") == kind for _, s in _signs(m))

    def back(m: ET.Element) -> bool:
        return any(s.get("direction") == "backward" for _, s in _signs(m))

    spans, start = [], None
    for i, m in enumerate(measures):
        if has(m, "start"):
            if start is not None:
                spans.append((start, i - 1))
            start = i
        if start is not None and (has(m, "stop") or has(m, "discontinue") or back(m)):
            spans.append((start, i))
            start = None
    if start is not None:
        spans.append((start, start))                     # mai chiusa: vale la sua prima battuta
    for m in measures:
        for b, s in _signs(m):
            if s.tag == "ending":
                b.remove(s)
    number, last = 0, None
    for k, (a, z) in enumerate(spans):
        number = number + 1 if number and last == a - 1 and back(measures[last]) else 1
        if number == 1 and not back(measures[z]):        # una 1ª volta che non torna indietro non esiste
            number = 0
            continue
        last = z
        _add(measures[a], "left", ET.Element("ending", {"number": str(number), "type": "start"}))
        _add(measures[z], "right", ET.Element("ending", {"number": str(number), "type": "stop"}))
    for m in measures:
        _prune(m)


def tidy(root: ET.Element) -> None:
    nodes = root.findall("part")
    parts = [n.findall("measure") for n in nodes]
    if not parts or not parts[0] or len({len(p) for p in parts}) != 1:
        return
    _drop_empty(parts, nodes)
    for p in parts:
        _forward_left(p)
        _number_endings(p)
        for n, m in enumerate(p, 1):
            m.set("number", str(n))
