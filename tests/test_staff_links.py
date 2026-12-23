"""Unione dei righi: quali segni verticali contano (veloci, senza homr). Misure vere del 2026-12-23."""
from types import SimpleNamespace as NS

from app.staff_links import real_connections

U = 10.0


def staff(min_x=100, max_x=1300):
    return NS(min_x=min_x, max_x=max_x, average_unit_size=U)


def mark(x, lean=0):
    return NS(center=(x, 0), top_left=(x - lean, 0), top_right=(x - lean, 0), bottom_left=(x + lean, 0), bottom_right=(x + lean, 0))


def test_riga_grigia_sul_bordo_destro_non_unisce():   # Bozza p.4: un solo segno, a 119 interlinee dall'inizio
    assert real_connections(staff(), staff(), [mark(1290)]) == []


def test_riga_grigia_vista_piu_volte_nella_stessa_x_non_unisce():
    assert real_connections(staff(), staff(), [mark(1290), mark(1292), mark(1290)]) == []


def test_linea_iniziale_unisce():
    m = [mark(102)]
    assert real_connections(staff(), staff(), m) == m


def test_inizio_del_rigo_sporco_basta_il_piu_vicino():
    m = [mark(102)]
    assert real_connections(staff(min_x=20), staff(), m) == m


def test_foto_storta_conta_l_estremo_del_segno():
    m = [mark(150, lean=45)]
    assert real_connections(staff(), staff(), m) == m


def test_margine_sinistro_tagliato_bastano_due_stanghette_vere():
    m = [mark(500), mark(900)]
    assert real_connections(staff(), staff(), m) == m


def test_nessun_segno():
    assert real_connections(staff(), staff(), []) == []
