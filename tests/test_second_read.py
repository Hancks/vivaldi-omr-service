import numpy as np
from defusedxml.ElementTree import fromstring
from PIL import Image

from app import pipeline, quality, second_read as T


def note(p, d):
    return f"<note>{'<rest/>' if p == 'R' else f'<pitch><step>{p[0]}</step><octave>{p[1]}</octave></pitch>'}<duration>{d}</duration></note>"


Q = 4                                  # quarto = 4 divisioni
A, B, C, D = (" ".join(x) for x in (("C4", "D4", "E4"), ("F4", "G4", "A4"), ("B4", "C5", "D5"), ("E5", "F5", "G5")))


def bar(text, d=Q, inside="", before=""):
    return f"<measure>{before}{''.join(note(p, d) for p in text.split())}{inside}</measure>"


def score(*bars, div=4, clef="G", ids=None):
    head = (f"<attributes><divisions>{div}</divisions><clef><sign>{clef}</sign><line>2</line></clef>"
            "<time><beats>3</beats><beat-type>4</beat-type></time></attributes>")
    text = "".join(bars).replace("<measure>", "<measure>" + head, 1)
    r = fromstring(f"<score-partwise><part-list/><part id='P1'>{text}</part></score-partwise>")
    for n, v in (ids or {}).items():
        r.findall("part/measure")[n - 1].set("id", v)
    return T.ET.tostring(r, encoding="unicode")


def lengths(xml):
    return [float(b.length) for b in T._bars(fromstring(xml).find("part"))]


BASE = [bar(A), bar(B), bar(C), bar(D), bar(A)]


def test_uguali_nessun_segno_anche_con_unita_diversa():
    twice = [bar(x, 2 * Q) for x in (A, B, C, D, A)]
    out = T.compare(score(*BASE), score(*twice, div=8))
    assert not out.doubts and not out.disagree and lengths(out.xml) == [3.0] * 5


def test_diverse_torna_solo_la_seconda():
    wrong = [bar(A), bar(B, 6), *BASE[2:]]
    out = T.compare(score(*wrong), score(*BASE))
    assert out.replaced == out.doubts == [2] and lengths(out.xml) == [3.0] * 5
    assert {"code": "READINGS_DIFFER", "bar": 2} in quality.check(out.xml)["checks"]


def test_diverse_torna_solo_la_prima_resta_ma_e_segnalata():
    out = T.compare(score(*BASE), score(bar(A), bar(B, 6), *BASE[2:]))
    assert not out.replaced and out.doubts == [2] and lengths(out.xml) == [3.0] * 5


def test_diverse_tornano_entrambe_resta_la_prima():
    out = T.compare(score(*BASE), score(bar(A), bar("F4 G4 B4"), *BASE[2:]))
    assert not out.replaced and out.doubts == [2] and "<step>A</step>" in out.xml.split("</measure>")[1]


def test_pausa_finta_che_non_torna_tolta_e_segnalata_col_cambio_di_chiave_salvo():
    key = "<attributes><key><fifths>1</fifths></key></attributes>"
    out = T.compare(score(BASE[0], BASE[1], bar("R", before=key), *BASE[2:]), score(*BASE))
    root = fromstring(out.xml)
    assert out.dropped == 1 and out.doubts == [2] and len(root.findall("part/measure")) == 5
    assert root.findall("part/measure")[2].findtext("attributes/key/fifths") == "1"
    assert [m.get("number") for m in root.findall("part/measure")] == list("12345")


def test_pausa_che_torna_non_si_toglie_mai():
    out = T.compare(score(BASE[0], BASE[1], bar("R", 12), *BASE[2:]), score(*BASE))
    assert out.dropped == 0 and out.doubts == [3] and len(lengths(out.xml)) == 6


def test_battuta_con_finale_o_vuota_non_si_toglie():
    ending = "<barline location='right'><ending type='stop' number='1'/></barline>"
    for odd in (bar("R", inside=ending), bar("")):
        out = T.compare(score(BASE[0], BASE[1], odd, *BASE[2:]), score(*BASE))
        assert out.dropped == 0 and out.doubts == [3]


def test_pausa_corta_vista_da_entrambe_resta():
    both = score(BASE[0], BASE[1], bar("R"), *BASE[2:])
    out = T.compare(both, both)
    assert out.dropped == 0 and len(lengths(out.xml)) == 6 and quality.check(out.xml)["checks"][0]["bar"] == 3


def test_battuta_con_note_vista_solo_dalla_seconda_si_aggiunge_se_torna():
    out = T.compare(score(BASE[0], BASE[1], *BASE[3:]), score(*BASE))
    assert out.added == out.doubts == [3] and len(lengths(out.xml)) == 5
    out = T.compare(score(BASE[0], BASE[1], *BASE[3:]), score(BASE[0], BASE[1], bar(C, 6), *BASE[3:]))
    assert not out.added and out.doubts == [2] and len(lengths(out.xml)) == 4


def test_ultimo_rigo_in_ombra_saltato_dalla_prima():
    end = "<barline location='right'><bar-style>light-heavy</bar-style></barline>"
    out = T.compare(score(*BASE[:4], bar(A, inside=end)), score(*BASE, bar(D), bar("R", 12), bar(B, inside=end)))
    ms = fromstring(out.xml).findall("part/measure")
    assert out.added == out.doubts == [6, 7, 8] and [m.find("barline") is not None for m in ms] == [False] * 7 + [True]


def test_pagina_letta_in_modo_troppo_diverso_non_si_sceglie():
    out = T.compare(score(*BASE), score(*[bar("G3 G3 G3", 6)] * 5))
    assert out.disagree and not out.doubts and lengths(out.xml) == [3.0] * 5
    assert quality.check(out.xml)["verdict"] == "suspect"


def test_altra_chiave_o_cambio_in_mezzo_non_si_scambia():
    wrong = [bar(A), bar(B, 6), *BASE[2:]]
    assert not T.compare(score(*wrong), score(*BASE, clef="F")).replaced
    middle = bar("F4 G4", inside="<attributes><clef><sign>F</sign></clef></attributes>" + note("A4", Q))
    assert not T.compare(score(*wrong), score(bar(A), middle, *BASE[2:])).replaced


def test_battuta_lunga_provata_dalla_seconda():
    long = bar("F4 G4 A4 F4")
    out = T.compare(score(bar(A), bar("F4 G4 A4 F4", 6), *BASE[2:]), score(bar(A), long, *BASE[2:], ids={2: "omr-long-P1-2"}))
    assert out.replaced == [2] and fromstring(out.xml).findall("part/measure")[1].get("id") == "omr-long-P1-2-doubt"
    assert quality.read_marks(fromstring(out.xml)).longer == [2]


def test_segni_rinumerati_unendo_le_pagine():
    page = T.compare(score(*BASE), score(bar(A), bar(B, 6), *BASE[2:])).xml
    bad = T.compare(score(*BASE), score(*[bar("G3 G3 G3", 6)] * 5)).xml
    checks = quality.check(pipeline._merge([page, page, bad]))["checks"]
    assert [c["bar"] for c in checks if c["code"] == "READINGS_DIFFER"] == [2, 7]
    assert {"code": "READINGS_DISAGREE"} in checks


def test_seconda_lettura_fallita_vale_la_prima(monkeypatch):
    def read(img, wd, name, bar_length=None):
        if name.endswith("_b"):
            raise pipeline.OMRError("OMR_FAILED", "x")
        return score(*BASE)
    monkeypatch.setattr(pipeline, "_run_homr", read)
    xml, deg = pipeline.page_to_musicxml(Image.new("RGB", (200, 200), "white"), "", 0)
    q = quality.check(xml)
    assert deg == 0 and q["verdict"] == "ok" and {"code": "SINGLE_READING"} in q["checks"]


def test_foto_corretta_ombra_via_note_restano():
    a = np.tile(np.linspace(120, 230, 800), (400, 1))
    for y in range(100, 151, 12):
        a[y:y + 2] = 20
    a[118:130, 300:314] = 15                       # testa di nota
    a[:, 700:760] = 90                             # striscia
    img = Image.fromarray(a.astype("uint8")).convert("RGB")
    assert T.staff_unit(np.asarray(img.convert("L"))) == 12
    b = np.asarray(T.clean(img).convert("L"))
    assert b[300, 50] > 240 and b[300, 600] > 240 and b[300, 730] > 240 and b[124, 307] < 60


def pitches(xml, n):
    return [p[2][1] for p in T._bars(fromstring(xml).find("part"))[n - 1].notes]


JUNK = bar("C6 A5", 2)                 # note inventate: non torna e non somiglia a niente


def test_battuta_inventata_tra_vicine_uguali_prende_la_seconda():
    out = T.compare(score(bar(A), bar(B), JUNK, bar(D), bar(A)), score(*BASE))
    assert pitches(out.xml, 3) == ["B", "C", "D"] and out.replaced == [3] and out.doubts == [3]


def test_battuta_inventata_poi_rigo_saltato():     # «Pirati dei Caraibi», ultimo rigo in ombra
    out = T.compare(score(bar(A), bar(B), bar(D), bar("R", 12), JUNK), score(bar(A), bar(B), bar(D), bar("R", 12), bar(C), bar(A), bar(B)))
    assert pitches(out.xml, 5) == ["B", "C", "D"] and out.added == [6, 7] and out.doubts == [5, 6, 7]


def test_battuta_inventata_con_vicina_diversa_resta_e_si_segnala():
    out = T.compare(score(bar(A), bar(B), JUNK, bar(A), bar(A)), score(*BASE))
    assert pitches(out.xml, 3) == ["C", "A"] and 3 in out.doubts
