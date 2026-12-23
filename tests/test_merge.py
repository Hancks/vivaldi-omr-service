"""Unione delle pagine (veloce, senza homr): nessuna parte va persa, l'inizio pagina resta segnato."""
from xml.etree.ElementTree import fromstring

from app.pipeline import _merge
from app.quality import check


def page(parts, bars, step="C"):
    pl = "".join(f'<score-part id="P{i+1}"><part-name>v{i+1}</part-name></score-part>' for i in range(parts))
    note = f"<note><pitch><step>{step}</step><octave>5</octave></pitch><duration>6</duration></note>"
    at = ("<attributes><divisions>2</divisions><time><beats>3</beats><beat-type>4</beat-type></time>"
          "<clef><sign>G</sign><line>2</line></clef></attributes>")
    ps = "".join(f'<part id="P{i+1}">' + "".join(f'<measure number="{b+1}">{at if b == 0 else ""}{note}</measure>' for b in range(bars))
                 + "</part>" for i in range(parts))
    return f"<score-partwise><part-list>{pl}</part-list>{ps}</score-partwise>"


def shape(xml):
    r = fromstring(xml)
    return r, [len(p.findall("measure")) for p in r.findall("part")]


def test_pagine_uguali_inizio_pagina_segnato():
    r, s = shape(_merge([page(2, 3), page(2, 4)]))
    assert s == [7, 7]
    for p in r.findall("part"):
        ms = p.findall("measure")
        assert [i for i, m in enumerate(ms) if m.find("print[@new-page='yes']") is not None] == [3]
        assert ms[3][0].tag == "print"
        assert [m.get("number") for m in ms] == [str(i + 1) for i in range(7)]


def test_pagina_2_con_piu_parti_niente_si_perde():
    x = _merge([page(1, 2), page(3, 2, "D")])
    r, s = shape(x)
    assert s == [4, 4, 4]
    assert x.count("<step>D</step>") == 6
    assert len(r.findall("part-list/score-part")) == 3
    assert r.findtext("identification/miscellaneous/miscellaneous-field[@name='omr-parts-per-page']") == "1,3"
    assert not [c for c in check(x)["checks"] if c["code"] == "BAR_DURATION_MISMATCH"]


def test_pagina_2_con_meno_parti_le_altre_tacciono():
    x = _merge([page(3, 2), page(1, 2, "D")])
    r, s = shape(x)
    assert s == [4, 4, 4]
    assert r.findall("part")[2].findall("measure")[3].find("note/rest") is not None
