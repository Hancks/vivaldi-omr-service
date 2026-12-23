"""Scelta del verso della foto (veloce, senza homr). Misure vere del 2026-12-23: a testa in giù può avere PIÙ note."""
from app.pipeline import _reading_score


def xml(good, bad, notes_per_bar=3):
    n = "<note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration></note>"
    at = "<attributes><divisions>1</divisions><time><beats>3</beats><beat-type>4</beat-type></time></attributes>"
    ms = [n * 3] * good + [n * (3 + notes_per_bar)] * bad
    ms.append(n * 3)
    return ("<score-partwise><part-list/><part id='P1'>" + "".join(
        f"<measure number='{i + 1}'>{at if i == 0 else ''}{m}</measure>" for i, m in enumerate(ms)) + "</part></score-partwise>")


def test_vince_chi_ha_piu_battute_giuste_non_piu_note():   # Glazunov p.2: 301 note storte contro 298 giuste
    giusta, capovolta = xml(49, 4), xml(18, 24, notes_per_bar=6)
    assert capovolta.count("<pitch>") > giusta.count("<pitch>")
    assert _reading_score(giusta) > _reading_score(capovolta)


def test_tempo_letto_male_vince_chi_ha_battute_tutte_uguali():
    # Bozza p.4: sestine senza numero, 2 battute «giuste» in entrambi i versi. Dritta: 33 su 39 durano 4,5 quarti.
    # Capovolta: durate sparse, e può averne perfino una giusta in più o più note (è successo sul server).
    n = "<note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration></note>"
    base = xml(3, 0)
    sparse = "".join(f"<measure number='{i + 9}'>{n * (4 + i % 9)}</measure>" for i in range(36))
    capovolta = base.replace("</part>", sparse + "</part>")
    dritta = xml(2, 36, notes_per_bar=2)
    assert capovolta.count("<pitch>") > dritta.count("<pitch>")
    assert _reading_score(dritta) > _reading_score(capovolta)


def test_a_parita_di_regolarita_vince_chi_ha_piu_note():
    assert _reading_score(xml(2, 37, notes_per_bar=3)) > _reading_score(xml(2, 37, notes_per_bar=2))
