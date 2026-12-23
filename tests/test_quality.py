"""Controlli di qualità su MusicXML costruiti a mano (veloci, senza homr)."""
from app.quality import check


def score(parts_measures: list[list[str]], beats=3, beat_type=4, divisions=2) -> str:
    parts_xml, plist = [], []
    for pi, measures in enumerate(parts_measures):
        pid = f"P{pi + 1}"
        plist.append(f'<score-part id="{pid}"><part-name>Voce {pi + 1}</part-name></score-part>')
        ms = []
        for mi, notes in enumerate(measures):
            attrs = (f"<attributes><divisions>{divisions}</divisions><time><beats>{beats}</beats>"
                     f"<beat-type>{beat_type}</beat-type></time></attributes>") if mi == 0 else ""
            ms.append(f'<measure number="{mi + 1}">{attrs}{notes}</measure>')
        parts_xml.append(f'<part id="{pid}">{"".join(ms)}</part>')
    return f'<score-partwise><part-list>{"".join(plist)}</part-list>{"".join(parts_xml)}</score-partwise>'


def n(d):  # nota di durata d (in divisioni)
    return f"<note><pitch><step>C</step><octave>5</octave></pitch><duration>{d}</duration></note>"


def rest(d):
    return f"<note><rest/><duration>{d}</duration></note>"


FULL = n(2) * 3  # 3/4 con divisions=2 → 3 quarti = 6 divisioni


def test_tutto_regolare_ok():
    r = check(score([[n(2), FULL, FULL, n(2)]]))
    assert r["verdict"] == "ok" and r["checks"] == []
    assert r["parts"] == [{"index": 0, "name": "Voce 1", "measures": 4}]


def test_anacrusi_e_battuta_finale_incomplete_non_sono_errori():
    assert check(score([[n(2), FULL, FULL, n(4)]]))["verdict"] == "ok"


def test_battuta_interna_corta_e_sospetta():
    # caso reale Stille Nacht: homr perde una croma → la battuta dura 2,5 invece di 3
    r = check(score([[n(2), FULL, n(1) + n(3) + n(1), FULL, n(2)]]))
    assert r["verdict"] == "suspect"
    assert r["checks"] == [{"code": "BAR_DURATION_MISMATCH", "part": 0, "bar": 3, "expected": 3.0, "found": 2.5}]


def test_accordi_e_backup_non_raddoppiano_la_durata():
    chord = "<note><chord/><pitch><step>E</step><octave>5</octave></pitch><duration>2</duration></note>"
    second_voice = "<backup><duration>6</duration></backup>" + rest(6)
    r = check(score([[n(2), n(2) + chord + n(2) + n(2) + second_voice, FULL, n(2)]]))
    assert r["verdict"] == "ok", r


def test_parti_con_numero_di_battute_diverso():
    r = check(score([[n(2), FULL, FULL], [n(2), FULL]]))
    assert {"code": "PART_MEASURE_COUNT_MISMATCH", "counts": [3, 2]} in r["checks"]


def test_nessuna_battuta():
    assert check(score([[]]))["checks"][0]["code"] == "NO_MEASURES"


FWD = '<barline location="left"><repeat direction="forward"/></barline>'
BWD = '<barline location="right"><repeat direction="backward"/></barline>'


def test_levare_dopo_ritornello_completato_dalla_fine_del_ritornello():
    # caso reale Minuetto (2026-12-23): battuta 1 vuota, levare di 1 quarto, ultima battuta di 2 quarti col ritornello
    assert check(score([["", FWD + n(2), FULL, FULL, n(4) + BWD]]))["verdict"] == "ok"
    # ritornello a metà brano: 2 quarti | 1 quarto
    assert check(score([[FULL, FULL, n(4) + BWD, FWD + n(2), FULL, n(4)]]))["verdict"] == "ok"


def test_battuta_corta_al_ritornello_ma_non_completata_resta_sospetta():
    r = check(score([["", FWD + n(2), FULL, FULL, n(3) + BWD]]))
    assert [c["bar"] for c in r["checks"]] == [2]


def test_battuta_corta_lontana_dal_ritornello_resta_sospetta():
    r = check(score([[FULL, FWD + FULL, n(2), FULL, n(4) + BWD]]))
    assert [c["bar"] for c in r["checks"]] == [3]
