"""Quali segni verticali uniscono davvero due righi nello stesso sistema.

homr unisce due righi vicini se UN segno verticale qualsiasi li tocca, in qualunque punto. Una riga grigia sul bordo
destro della foto bastava a unire 13 righi di una parte sola (caso reale 2026-12-23 → «13 voci»).
Misurato su 10 pagine: le unioni vere hanno sempre un segno a 0-0,4 interlinee dall'inizio del rigo e altri 3-8 lungo
il rigo (stanghette); la riga grigia ne ha uno solo, a 117-125 interlinee.
Regola: vale un segno all'INIZIO del rigo, oppure segni in almeno due posizioni diverse (stanghette vere: copre il
margine sinistro tagliato). homr su disco non viene modificato: `install()` sostituisce la funzione in memoria.
"""
from __future__ import annotations

LEFT_TOLERANCE = 3.0    # interlinee dall'inizio del rigo
DISTINCT_GAP = 4.0      # interlinee tra due segni perché contino come posizioni diverse


def real_connections(staff1, staff2, connections: list) -> list:
    if not connections:
        return []
    unit = staff1.average_unit_size
    for s in connections:
        # foto storta: del segno contano anche gli estremi, non solo il centro
        xs = [s.center[0], s.top_left[0], s.top_right[0], s.bottom_left[0], s.bottom_right[0]]
        # il rigo più vicino, non entrambi: homr a volte fa sbordare a sinistra uno dei due
        if min(abs(x - st.min_x) for x in xs for st in (staff1, staff2)) <= LEFT_TOLERANCE * unit:
            return connections
    centers = [s.center[0] for s in connections]
    return connections if max(centers) - min(centers) >= DISTINCT_GAP * unit else []


def install() -> None:
    """Nel processo di lavoro, una volta sola (idempotente)."""
    import homr.brace_dot_detection as b

    original = b._get_connections_between_staffs
    if getattr(original, "_filtered", False):
        return

    def filtered(staff1, staff2, brace_dot):
        return real_connections(staff1, staff2, original(staff1, staff2, brace_dot))

    filtered._filtered = True
    b._get_connections_between_staffs = filtered
