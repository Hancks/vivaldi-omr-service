"""Gruppi irregolari dalle travature: logica pura + travature disegnate. Il caso vero è in design-log (Bozza p.4)."""
from fractions import Fraction as F
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from app import pipeline, quality, rhythm as R

U = 10.0


def bar(*groups, start=100, step=16, gap=34, seen=None):
    """Ogni gruppo = durate in quarti (negativa = pausa). Ritorna (battuta, travature)."""
    events, beams, x = [], [], start
    for gi, g in enumerate(groups):
        first = last = None
        for d in g:
            events.append(R.Event(F(abs(d)), F(abs(d)), float(x), 0, d < 0))
            if d > 0 and abs(d) < 1:
                first, last = first if first is not None else x, x
            x += step
        if first is not None and last > first and (seen is None or gi in seen):
            beams.append(R.Beam(first, last))
        x += gap - step
    return R.Bar(events), beams


def page(*specs, seen=None, known=None):
    bars, beams = [], {}
    for i, groups in enumerate(specs):
        b, bm = bar(*groups, seen=(seen or {}).get(i))
        for e in b.events:
            e.row = i
        bars.append(b)
        beams[i] = bm
    return bars, R.decide(bars, beams, U, known)


S, E, Q = F(1, 4), F(1, 2), F(1)
SIX = [S] * 4 + [E]            # ♬♬♪ = una sestina
SIX6 = [S] * 6


def ratios(groups):
    return [g.ratio for g in groups]


def test_sestine_senza_numero_danno_tre_quarti():
    bars, (length, changed, longer) = page([SIX] * 3, [SIX6] * 3, [SIX, SIX6, SIX], [SIX] * 3)
    assert length == 3 and longer == [] and set(changed) == {0, 1, 2, 3}
    assert all(ratios(g) == [(6, 4)] * 3 for g in changed.values())


def test_battuta_con_un_gruppo_in_piu_resta_piu_lunga():
    _, (length, changed, longer) = page([SIX] * 3, [SIX] * 3, [SIX] * 3, [SIX6] * 4)
    assert length == 3 and longer == [3] and ratios(changed[3]) == [(6, 4)] * 4


def test_gruppo_in_piu_senza_travature_non_si_tocca():
    _, (_, changed, longer) = page([SIX] * 3, [SIX] * 3, [SIX] * 3, [SIX6] * 4, seen={3: {3}})
    assert 3 not in changed and longer == []


def test_settimina_e_pausa_dalla_parte_giusta():
    _, (_, changed, _) = page([SIX] * 3, [SIX] * 3, [SIX] * 3, [[-S] + [S] * 5, [-S] + [S] * 5, [S] * 7])
    assert ratios(changed[3]) == [(6, 4), (6, 4), (7, 4)]


def test_terzine_di_crome_hanno_il_tre():
    normal = [[S] * 4] * 4
    _, (length, changed, _) = page(normal, normal, normal, [[F(2)], [E] * 3, [E] * 3])
    assert length == 4 and list(changed) == [3] and [r for r in ratios(changed[3]) if r] == [(3, 2)] * 2


def test_brano_normale_non_cambia():
    normal = [[S] * 4, [E] * 2, [Q]]
    _, (length, changed, longer) = page(*[normal] * 6)
    assert length == 3 and not changed and not longer


def test_battuta_giusta_non_si_tocca_mai():
    # due gruppi da sei semicrome in un 3/4 (12 semicrome): la battuta torna già
    _, (_, changed, _) = page([[S] * 4] * 3, [[S] * 4] * 3, [[S] * 4] * 3, [SIX6] * 2)
    assert not changed


def test_poche_prove_nessun_tempo():
    assert page([SIX] * 3, [SIX] * 3)[1] == (None, {}, [])


def test_senza_travature_nessun_tempo():
    assert page([SIX] * 3, [SIX] * 3, [SIX] * 3, seen={0: set(), 1: set(), 2: set()})[1][0] is None


def test_posizione_che_torna_indietro_non_conta():
    specs = [[SIX] * 3] * 4
    bars, beams = [], {}
    for i, g in enumerate(specs):
        b, beams[i] = bar(*g)
        for e in b.events:
            e.row = i
        bars.append(b)
    bars[0].events[10].x = bars[0].events[6].x        # caso reale: Bozza, battuta 2
    _, changed, _ = R.decide(bars, beams, U)
    assert ratios(changed[0]) == [(6, 4)] * 3


def test_tempo_dalla_pagina_prima():
    assert set(page([SIX] * 3, known=F(3))[1][1]) == {0}


# ------------------------------------------------- trovati dalla verifica avversariale 2026-12-24

def test_una_sola_terzina_senza_prova_resta_segnalata():
    # ♪♬♩♩ letto ♪♪♪♩♩: potrebbe essere un errore di lettura
    normal = [[S] * 4] * 3
    _, (length, changed, _) = page(normal, normal, normal, [[E] * 3, [Q], [Q]], seen={3: set()})
    assert length == 3 and not changed


def test_dodici_semicrome_a_sei_non_diventano_due_quarti():
    _, (_, changed, _) = page(*[[SIX6] * 2] * 5)
    assert not changed


@pytest.mark.parametrize("groups", [[[E] * 3] * 3, [[Q], [E] * 3, [E] * 3]])
def test_tempo_ereditato_smentito_dalla_pagina(groups):
    # 9/8 vero e 4/4 vero dopo una pagina in 3/4
    assert page(*[groups] * 6, seen={i: set() for i in range(6)}, known=F(3))[1] == (None, {}, [])


# ------------------------------------------------- foto dell'utente 2026-12-24 (Bozza p.4, bordo dello schermo a destra)

def test_nota_tra_due_travature_sovrapposte():
    beams = {0: [R.Beam(680, 806), R.Beam(793, 889)]}
    assert R._beam_of(R.Event(S, S, 794, 0), beams, U) == 1        # la seconda comincia da lei
    assert R._beam_of(R.Event(S, S, 776, 0), beams, U) == 0


def test_settimina_accanto_a_quintina_non_e_provata():
    normal = [SIX, SIX, SIX]
    _, (length, changed, longer) = page(normal, normal, normal, [SIX6, SIX6, [S] * 7, [S] * 5])
    assert length == 3 and 3 not in changed and not longer


def test_pagina_di_sestine_vale_anche_dove_le_travature_non_si_vedono():
    normal = [SIX, SIX, SIX]
    _, (_, changed, _) = page(*[normal] * 6, [SIX, SIX6, SIX6], seen={6: {0}})
    assert ratios(changed[6]) == [(6, 4)] * 3
    _, (_, changed, _) = page(*[normal] * 6, [SIX, SIX6, SIX6], seen={6: set()})
    assert 6 not in changed                                          # nessuna prova sua: resta segnalata


# ------------------------------------------------- travature disegnate

def draw(thick=5, beams=2, slope=0.0):
    img = np.full((256, 700), 225, np.uint8)
    for k in range(5):
        img[100 + 10 * k:102 + 10 * k, 20:680] = 60
    for x0 in (100, 300):
        for n in range(6):
            x = x0 + 16 * n
            y = int(170 + slope * (x - x0))
            img[115:y, x:x + 2] = 10
            img[111:119, x:x + 10] = 10
        for x in range(x0, x0 + 82):
            for b in range(beams):
                y = int(170 + slope * (x - x0)) - 8 * b
                img[y - thick:y, x] = 10
    return img


@pytest.mark.parametrize("slope", [0.0, 0.25, -0.25])
def test_travature_trovate(slope):
    found = R.find_beams(draw(slope=slope), U)
    assert len(found) == 2
    for b, x0 in zip(found, (100, 300)):
        assert abs(b.x0 - x0) <= U and abs(b.x1 - (x0 + 81)) <= U


def test_righe_e_linee_sottili_non_sono_travature():
    assert R.find_beams(draw(thick=2, beams=1), U) == []


# ------------------------------------------------- aggancio a homr

def symbols(*rhythms):
    from homr.transformer.vocabulary import EncodedSymbol
    return [EncodedSymbol(r, "C5", "_", "_", "_", "upper") if r[:4] in ("note", "rest") else EncodedSymbol(r) for r in rhythms]


def test_musicxml_con_gruppi_e_tempo(monkeypatch):
    from homr.music_xml_generator import XmlGeneratorArguments, generate_xml
    R.install()
    one = ["note_16"] * 4 + ["note_8"]
    voice = symbols("clef_G2", "timeSignature/4", *([*one * 3, "barline"] * 4))
    beams, x = [], 100
    for s in voice:
        if s.rhythm.startswith("note"):
            s._seen = (float(x), 0)
            if s.rhythm == "note_8":
                beams.append(R.Beam(x - 64, x))
                x += 18
            x += 16
    R.begin(None)
    R._page.update(rows={0: beams}, unit=U)
    assert R.rewrite([voice]) == {"length": "3", "changed": 4, "longer": [([], 4)]}
    xml = generate_xml(XmlGeneratorArguments(False, None, None), [voice], "")
    assert (xml.findtext(".//beats"), xml.findtext(".//beat-type")) == ("3", "4")
    assert {n.findtext("time-modification/actual-notes") for n in xml.iter("note")} == {"6"}
    m = xml.find("part/measure")
    assert [t.get("type") for t in m.iter("tuplet")] == ["start", "stop"] * 3
    assert quality._measure_length(m, int(xml.findtext(".//divisions"))) == 3
    assert len(list(xml.iter("note"))) == 60


def test_senza_tempo_scritto_non_si_decide():
    R.begin(None)
    assert R.rewrite([symbols("clef_G2", *["note_16"] * 6, "barline")]) is None


def test_nove_ottavi_non_si_tocca():
    R.begin(None)
    assert R.rewrite([symbols("clef_G2", "timeSignature/8", *["note_16"] * 18, "barline")]) is None


def test_tempo_che_cambia_a_meta_pagina():
    R.begin("3")
    v = symbols("clef_G2", *["note_4"] * 3, "barline", "timeSignature/4", *["note_4"] * 4, "barline")
    assert R.rewrite([v]) is None and R.new_time()


def test_tempo_nuovo_non_esaminato_azzera_quello_ereditato(monkeypatch):
    seen, lengths = [], iter(["3", "0", None])

    def fake(img, wd, i, bar_length=None):
        seen.append(bar_length)
        root = ET.fromstring(score(2, examined=False))
        R.write_marks(root, [], next(lengths), examined=False)
        return ET.tostring(root, encoding="unicode"), 0

    monkeypatch.setattr(pipeline, "iter_pages", lambda images: iter([object()] * 3))
    monkeypatch.setattr(pipeline, "page_to_musicxml", fake)
    pipeline.transcribe([("a.png", b"")])
    assert seen == [None, "3", None]


def parts(*rows):
    """Ogni riga = durate delle battute; negativa = battuta di pausa."""
    out = "".join(f'<part id="P{k}">' + "".join(f'<measure number="{i}"><note>{"<rest/>" if d < 0 else "<pitch/>"}<duration>{abs(d)}</duration></note></measure>'
                                                for i, d in enumerate(row, 1)) + "</part>" for k, row in enumerate(rows, 1))
    return ET.fromstring(f"<score-partwise>{out}</score-partwise>")


def test_segno_sulla_battuta_giusta_dopo_le_pause():
    assert R.long_measures(parts([-3, -3, -3, -3, 3, 3, 3, 4, 3]), [([4], 5)]) == [8]
    assert R.long_measures(parts([-3, 3, 4]), [([2], 3)]) == []            # non si corrispondono: nessun segno


def test_lunga_in_una_parte_sola_resta_sospetta():
    assert R.long_measures(parts([3, 4, 3], [3, 3, 3]), [([2], 3), ([], 3)]) == []
    assert R.long_measures(parts([3, 4, 3], [3, -3, 3]), [([2], 3), ([], 2)]) == [2]


# ------------------------------------------------- segni nel file

def score(n, longer=(), examined=True, extra=None):
    ms = "".join(f'<measure number="{i}">{"<attributes><divisions>1</divisions><time><beats>3</beats><beat-type>4</beat-type></time></attributes>" if i == 1 else ""}'
                 f'<note><rest/><duration>{4 if i == extra else 3}</duration></note></measure>' for i in range(1, n + 1))
    root = ET.fromstring(f'<score-partwise><part-list><score-part id="P1"><part-name/></score-part></part-list><part id="P1">{ms}</part></score-partwise>')
    if examined:
        R.write_marks(root, list(longer), "3")
    return ET.tostring(root, encoding="unicode")


def test_segni_rinumerati_unendo_le_pagine():
    marks = R.read_marks(ET.fromstring(pipeline._merge([score(4, [2]), score(3, [3])]).split("?>", 1)[1]))
    assert marks.examined and marks.longer == [2, 7]
    marks = R.read_marks(ET.fromstring(pipeline._merge([score(4, [2]), score(3, examined=False)]).split("?>", 1)[1]))
    assert not marks.examined and marks.longer == [2]


def test_battuta_irregolare_non_rende_sospetti():
    q = quality.check(score(5, [3], extra=3))
    assert q["verdict"] == "ok" and q["checks"] == [{"code": "IRREGULAR_BAR", "bar": 3}]
    assert quality.check(score(5, [], extra=3))["verdict"] == "suspect"
