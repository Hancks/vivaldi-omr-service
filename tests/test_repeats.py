from defusedxml.ElementTree import fromstring

from app import repeats

N, R = "<note><pitch><step>C</step><octave>4</octave></pitch><duration>12</duration></note>", "<note><rest/><duration>12</duration></note>"


def b(side, *signs):
    return f"<barline location='{side}'>{''.join(signs)}</barline>"


def e(n, kind):
    return f"<ending number='{n}' type='{kind}'/>"


BACK, FWD = "<repeat direction='backward'/>", "<repeat direction='forward'/>"


def run(*bars, parts=1):
    body = "".join(f"<measure>{x}</measure>" for x in bars)
    root = fromstring("<score-partwise>" + f"<part>{body}</part>" * parts + "</score-partwise>")
    repeats.tidy(root)
    return root.findall("part")[0].findall("measure")


def signs(m):
    return [(x.get("location"), s.get("number") or "", s.get("type") or s.get("direction")) for x in m.findall("barline") for s in x if s.tag != "bar-style"]


def test_volte_come_le_scrive_homr():          # Stille Nacht, foto dell'utente
    ms = run(N, b("right", FWD) + N, b("left", e(1, "start")) + N + b("right", BACK), b("right", e(1, "stop")),
             b("left", e(2, "start")) + N, b("right", e(2, "stop")), N,
             b("left", e(4, "start")) + N + b("right", BACK), b("right", e(4, "stop")), b("left", e(5, "start")) + N, b("right", e(5, "stop")))
    assert len(ms) == 7 and [m.get("number") for m in ms] == list("1234567")
    assert signs(ms[1]) == [("left", "", "forward")]
    assert signs(ms[2]) == [("left", "1", "start"), ("right", "1", "stop"), ("right", "", "backward")]
    assert signs(ms[3]) == [("left", "2", "start"), ("right", "2", "stop")]
    assert signs(ms[5])[0] == ("left", "1", "start") and signs(ms[6]) == [("left", "2", "start"), ("right", "2", "stop")]


def test_chiusura_senza_inizio_e_prima_volta_senza_ritornello_spariscono():
    ms = run(N + b("right", e(1, "stop")), b("left", e(3, "start")) + N, N + b("right", e(3, "stop")))
    assert not any(signs(m) for m in ms)


def test_battuta_di_pausa_non_si_tocca():
    assert len(run(N, R, N)) == 3


def test_vuota_in_una_parte_sola_resta():
    root = fromstring(f"<score-partwise><part><measure>{N}</measure><measure/></part><part><measure>{N}</measure><measure>{N}</measure></part></score-partwise>")
    repeats.tidy(root)
    assert [len(p.findall("measure")) for p in root.findall("part")] == [2, 2]


def test_cambio_di_chiave_nella_vuota_passa_alla_seguente():
    ms = run(N, "<attributes><key><fifths>2</fifths></key></attributes>", N)
    assert len(ms) == 2 and ms[1].findtext("attributes/key/fifths") == "2"


def test_ritornello_semplice_resta():
    ms = run(b("left", FWD) + N, N + b("right", BACK), N)
    assert signs(ms[0]) == [("left", "", "forward")] and signs(ms[1]) == [("right", "", "backward")]
