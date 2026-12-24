"""Da immagini a MusicXML con homr.

- homr gira in **processi di lavoro persistenti** (uno per lavoro in parallelo): i modelli restano caricati tra una pagina
  e l'altra. Misurato su Aruba CS GP.8-16 (2026-11-29): 31,2 s → 25,9 s a pagina con **note identiche** (stessa
  accuratezza vs verità). Il titolo NON viene letto (OCR del titolo spento: a noi non serve e costa tempo).
  Ogni processo viene rinnovato dopo `OMR_TASKS_PER_WORKER` pagine (difesa contro perdite di memoria).
- Orientamento EXIF applicato prima di tutto.
- Foglio di lato (righi verticali, `is_sideways`) → si leggono le rotazioni 90°/270° in parallelo e si tiene la migliore.
  Foglio dritto: se homr non trova righi, si riprova ruotando di 90° e 270°.
- Più pagine → le battute delle pagine successive vengono accodate alle stesse parti e rinumerate; nessuna parte si perde.
- Ogni pagina si legge DUE volte, com'è e con lo sfondo corretto, e si confronta (`second_read`).
- I righi si uniscono solo con segni veri (`staff_links`).
"""
from __future__ import annotations

import concurrent.futures as cf
import copy
import io
import multiprocessing as mp
import os
import sys
import tempfile
import threading
import warnings
import xml.etree.ElementTree as ET  # solo per serializzare

from defusedxml.ElementTree import fromstring as safe_fromstring
from PIL import Image, ImageOps

from . import repeats, rhythm, second_read

PAGE_TIMEOUT_S = int(os.environ.get("OMR_PAGE_TIMEOUT_S", "180"))
WORKERS = int(os.environ.get("OMR_MAX_PARALLEL", "2"))
TASKS_PER_WORKER = int(os.environ.get("OMR_TASKS_PER_WORKER", "50"))
MAX_PAGE_PIXELS = int(os.environ.get("OMR_MAX_PAGE_PIXELS", str(40_000_000)))  # ~ A4 a 600 dpi; una foto da 48 MP va ridotta
PDF_DPI = 300

# Pillow: oltre il tetto niente avvisi, errore (difesa contro le «bombe di decompressione»)
Image.MAX_IMAGE_PIXELS = MAX_PAGE_PIXELS
warnings.simplefilter("error", Image.DecompressionBombWarning)

_weights_ok = False  # per processo di lavoro
_pool: cf.ProcessPoolExecutor | None = None
_pool_lock = threading.Lock()
_pdfium_lock = threading.Lock()  # PDFium NON è thread-safe: ogni uso (apri/conta/disegna/chiudi) passa da qui


def _homr_page(path: str, bar_length: str | None = None) -> str | None:
    """Eseguito DENTRO un processo di lavoro: homr in-process (modelli caricati una volta per processo)."""
    import homr.main as hm
    from homr.music_xml_generator import XmlGeneratorArguments

    from . import staff_links

    staff_links.install()
    rhythm.install()
    rhythm.begin(bar_length)
    global _weights_ok
    if not _weights_ok:  # modelli CPU (fp32): idempotente, scarica solo se mancano
        hm.download_weights(segnet_use_gpu=False, transformer_use_gpu=False, coreml_encoder=False)
        _weights_ok = True
    cfg = hm.ProcessingConfig(enable_debug=False, enable_cache=False, write_staff_positions=False,
                              read_staff_positions=False, selected_staff=-1, transformer_use_gpu=False,
                              segnet_use_gpu=False, coreml_encoder=False, title_detection=False)
    try:
        hm.process_image(path, cfg, XmlGeneratorArguments(False, None, None))
    except Exception as e:  # noqa: BLE001
        if "No staffs found" in str(e):
            return None
        raise RuntimeError(f"{type(e).__name__}: {e}"[:500]) from None
    out = path.rsplit(".", 1)[0] + ".musicxml"
    if not os.path.exists(out):
        return None
    xml = open(out, encoding="utf-8").read()
    found = rhythm.result()
    root = safe_fromstring(xml)
    repeats.tidy(root)
    if found is None and not rhythm.new_time():
        return ET.tostring(root, encoding="unicode", xml_declaration=True)
    if found is None:       # tempo nuovo non esaminato: «0» = non passare alla pagina dopo quello vecchio
        rhythm.write_marks(root, [], "0", examined=False)
    else:
        rhythm.write_marks(root, rhythm.long_measures(root, found["longer"]), found["length"])
    return ET.tostring(root, encoding="unicode", xml_declaration=True)


def _get_pool() -> cf.ProcessPoolExecutor:
    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = cf.ProcessPoolExecutor(max_workers=WORKERS, mp_context=mp.get_context("spawn"),
                                           max_tasks_per_child=TASKS_PER_WORKER)
        return _pool


def _reset_pool(only: cf.ProcessPoolExecutor | None = None) -> None:
    """Butta via il pool UCCIDENDO i processi (un homr bloccato non termina da solo con shutdown).

    `only`: resetta solo se il pool corrente è ancora quello (evita doppi reset quando più lavori lo trovano rotto)."""
    global _pool
    with _pool_lock:
        pool = _pool
        if pool is None or (only is not None and pool is not only):
            return
        _pool = None
    procs = list((getattr(pool, "_processes", None) or {}).values())
    for p in procs:
        try:
            p.kill()
        except Exception:  # noqa: BLE001
            pass
    pool.shutdown(wait=False, cancel_futures=True)
    for p in procs:
        p.join(timeout=5)


def run_in_pool(fn, *args):
    """Esegue fn(*args) in un processo di lavoro.

    - Oltre PAGE_TIMEOUT_S → il pool viene resettato (processi uccisi) e il lavoro fallisce con TIMEOUT.
    - Se il pool viene buttato via per colpa di un ALTRO lavoro (o un processo muore), si riprova UNA volta
      su un pool nuovo: i lavori «innocenti» non falliscono. Due crolli di fila → OMR_FAILED.
    """
    for attempt in (1, 2):
        pool = _get_pool()
        try:
            fut = pool.submit(fn, *args)
        except RuntimeError:  # pool chiuso da un altro lavoro, o ROTTO (un processo inattivo morto, es. OOM)
            _reset_pool(only=pool)   # senza, un pool rotto resterebbe in uso e ogni lavoro fallirebbe
            if attempt == 2:
                raise OMRError("OMR_FAILED", "processo di lavoro non disponibile") from None
            continue
        try:
            return fut.result(timeout=PAGE_TIMEOUT_S)
        except cf.TimeoutError as e:
            _reset_pool(only=pool)
            raise OMRError("TIMEOUT", f"homr oltre {PAGE_TIMEOUT_S}s") from e
        except (cf.process.BrokenProcessPool, cf.CancelledError) as e:
            _reset_pool(only=pool)
            if attempt == 2:
                raise OMRError("OMR_FAILED", "processo di lavoro interrotto") from e
        except RuntimeError as e:
            raise OMRError("OMR_FAILED", str(e)) from e
    raise OMRError("OMR_FAILED", "processo di lavoro interrotto")


class OMRError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _is_pdf(data: bytes, filename: str) -> bool:
    return filename.lower().endswith(".pdf") or data[:4] == b"%PDF"


def count_pages(data: bytes, filename: str) -> int:
    """Pagine che un file produrrà (un PDF conta le sue pagine). Non disegna nulla."""
    if not _is_pdf(data, filename):
        return 1
    import pypdfium2 as pdfium  # dipendenza di homr
    with _pdfium_lock:
        try:
            pdf = pdfium.PdfDocument(data)
        except Exception as e:  # noqa: BLE001
            raise OMRError("INVALID_INPUT", f"PDF non leggibile: {filename}") from e
        try:
            return len(pdf)
        finally:
            pdf.close()


def _open_image(data: bytes, filename: str) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(data))  # legge solo l'intestazione: le dimensioni sono note prima di decodificare
    except Image.DecompressionBombError as e:
        raise OMRError("TOO_LARGE", f"{filename}: immagine troppo grande") from e
    except Exception as e:  # noqa: BLE001
        raise OMRError("INVALID_INPUT", f"immagine non leggibile: {filename}") from e
    w, h = img.size
    if w * h > MAX_PAGE_PIXELS:
        raise OMRError("TOO_LARGE", f"{filename}: {w}×{h} pixel, oltre il massimo di {MAX_PAGE_PIXELS // 1_000_000} MP")
    try:
        return ImageOps.exif_transpose(img).convert("RGB")
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as e:
        raise OMRError("TOO_LARGE", f"{filename}: immagine troppo grande") from e
    except Exception as e:  # noqa: BLE001
        raise OMRError("INVALID_INPUT", f"immagine non leggibile: {filename}") from e


def _iter_pdf(data: bytes, filename: str):
    import pypdfium2 as pdfium
    with _pdfium_lock:
        try:
            pdf = pdfium.PdfDocument(data)
        except Exception as e:  # noqa: BLE001
            raise OMRError("INVALID_INPUT", f"PDF non leggibile: {filename}") from e
        n = len(pdf)
    try:
        for i in range(n):
            with _pdfium_lock:  # il lock NON resta preso durante homr (il yield è fuori)
                page = pdf[i]
                w_pt, h_pt = page.get_size()
                scale = PDF_DPI / 72
                if w_pt * h_pt * scale * scale > MAX_PAGE_PIXELS:  # pagina enorme: riduci la risoluzione, non la memoria
                    scale = (MAX_PAGE_PIXELS / (w_pt * h_pt)) ** 0.5 * 0.999
                img = page.render(scale=scale).to_pil().convert("RGB")
                page.close()
            yield img  # una pagina alla volta
    finally:
        with _pdfium_lock:
            pdf.close()


def iter_pages(images: list[tuple[str, bytes]]):
    """Le pagine del lavoro, disegnate UNA ALLA VOLTA (mai tutte in memoria insieme)."""
    for fn, data in images:
        if _is_pdf(data, fn):
            yield from _iter_pdf(data, fn)
        else:
            yield _open_image(data, fn)


def _run_homr(img: Image.Image, workdir: str, name: str, bar_length: str | None = None) -> str | None:
    path = os.path.join(workdir, f"{name}.png")
    img.save(path)
    return run_in_pool(_homr_page, path, bar_length)


def _second_reading(img: Image.Image, workdir: str, name: str, bar_length: str | None) -> str | None:
    """Lettura della foto corretta. È un controllo in più: se fallisce vale la prima lettura (e lo si scrive)."""
    try:
        return _run_homr(second_read.clean(img), workdir, f"{name}_b", bar_length)
    except Exception as e:  # noqa: BLE001
        print(f"seconda lettura non riuscita: {type(e).__name__}: {e}", file=sys.stderr)
        return None


def _confirmed(first: str, second: str | None) -> str:
    try:
        if second:
            return second_read.compare(first, second).xml
    except Exception as e:  # noqa: BLE001
        print(f"confronto non riuscito: {type(e).__name__}: {e}", file=sys.stderr)
    root = safe_fromstring(first)
    rhythm.set_field(root, second_read.READINGS_FIELD, "single")
    return ET.tostring(root, encoding="unicode", xml_declaration=True)


def _read_twice(img: Image.Image, workdir: str, name: str, bar_length: str | None) -> str | None:
    """Le due letture in parallelo, già confrontate. None = nessun rigo nella foto com'è."""
    with cf.ThreadPoolExecutor(max_workers=2) as ex:
        second = ex.submit(_second_reading, img, workdir, name, bar_length)
        first = _run_homr(img, workdir, name, bar_length)
        return _confirmed(first, second.result()) if first is not None else None


SIDEWAYS_RATIO = 1.5   # misurato 2026-12-20 su 10 foto/PDF (dritte e ruotate): margine sempre ≥ 3×


def is_sideways(img: Image.Image) -> bool:
    """Vero se i righi sono VERTICALI (foglio di lato, es. iPad tenuto in orizzontale sopra un foglio verticale).

    Conta i bordi «lunghi» orizzontali e verticali (gradiente coerente per 25 pixel, su copia ≤1000 px): in uno spartito
    dritto dominano quelli orizzontali (righi). Serve perché homr su un foglio di lato spesso NON fallisce: scambia le
    stanghette per righi e legge spazzatura, quindi il ritento su «No staffs found» non basta."""
    import numpy as np

    g = img.convert("L")
    g.thumbnail((1000, 1000))
    a = np.asarray(g, dtype=np.float32) / 255
    if a.shape[0] < 30 or a.shape[1] < 30:
        return False
    k, th = 25, 0.15 * 25
    gy = np.abs(np.diff(a, axis=0))
    gx = np.abs(np.diff(a, axis=1))
    cy = np.cumsum(gy, axis=1)
    cx = np.cumsum(gx, axis=0)
    horiz = ((cy[:, k:] - cy[:, :-k]) > th).mean()
    vert = ((cx[k:, :] - cx[:-k, :]) > th).mean()
    return vert > SIDEWAYS_RATIO * horiz


def _pitched_notes(xml: str) -> int:
    return xml.count("<pitch>")


def _reading_score(xml: str) -> tuple[bool, int, int]:
    """Quanto è credibile una lettura: verdetto, regolarità, note. Le sole note ingannano: a testa in giù homr ne può
    leggere di più (Glazunov p.2: 301 note con 24 battute storte, contro 298 con 4).
    Regolarità = battute con la durata più comune meno le altre: vale anche quando il tempo è letto male e nessuna
    battuta «torna» (Bozza p.4, sestine senza numero: dritta 33 uguali su 39, capovolta 21 su 34)."""
    from collections import Counter

    from . import quality

    lengths: Counter = Counter()
    for part in safe_fromstring(xml).findall("part"):
        divisions = 1
        for m in part.findall("measure"):
            for d in m.findall("attributes/divisions"):
                divisions = int(d.text or divisions)
            lengths[quality._measure_length(m, divisions)] += 1
    del lengths[0]
    common = max(lengths.values(), default=0)
    return quality.check(xml)["verdict"] == "ok", 2 * common - sum(lengths.values()), _pitched_notes(xml)


def page_to_musicxml(img: Image.Image, workdir: str, idx: int, bar_length: str | None = None) -> tuple[str, int]:
    """Ritorna (musicxml, gradi di rotazione applicati).

    Foglio di lato → si leggono IN PARALLELO le due rotazioni (90°/270°: non si sa da che parte è girato) e si tiene la
    lettura migliore (`_reading_score`). Foglio dritto → 0°, e 90°/270° solo se homr non trova righi."""
    if is_sideways(img):
        cands = {deg: img.rotate(deg, expand=True) for deg in (90, 270)}
        with cf.ThreadPoolExecutor(max_workers=2) as ex:
            futs = {deg: ex.submit(_run_homr, im, workdir, f"p{idx}_r{deg}", bar_length) for deg, im in cands.items()}
            results = {deg: f.result() for deg, f in futs.items()}
        good = [(_reading_score(x), deg, x) for deg, x in results.items() if x]
        if good:
            _, deg, xml = max(good)
            return _confirmed(xml, _second_reading(cands[deg], workdir, f"p{idx}_r{deg}", bar_length)), deg
        xml = _read_twice(img, workdir, f"p{idx}_r0", bar_length)   # rilevazione sbagliata: ultima prova dritta
        if xml is not None:
            return xml, 0
    else:
        for deg in (0, 90, 270):
            cand = img if deg == 0 else img.rotate(deg, expand=True)
            xml = _read_twice(cand, workdir, f"p{idx}_r{deg}", bar_length)
            if xml is not None:
                return xml, deg
    raise OMRError("NO_STAFF_FOUND", f"nessun pentagramma trovato nella pagina {idx + 1} (anche ruotandola)")


def _silent_measures(like: ET.Element) -> list[ET.Element]:
    """Battute di pausa lunghe quanto quelle di `like` (parte che in quella pagina non c'è)."""
    from .quality import _measure_length

    out, divisions = [], 1
    for i, src in enumerate(like.findall("measure")):
        m = ET.Element("measure")
        for at in src.findall("attributes"):
            divisions = int(at.findtext("divisions") or divisions)
            keep = [c for c in at if c.tag in ("divisions", "key", "time") or (i == 0 and c.tag == "clef")]
            if keep:
                new = ET.SubElement(m, "attributes")
                for c in keep:
                    new.append(copy.deepcopy(c))
        n = ET.SubElement(m, "note")
        ET.SubElement(n, "rest", {"measure": "yes"})
        ET.SubElement(n, "duration").text = str(int(_measure_length(src, divisions) * divisions))
        out.append(m)
    return out


def _mark_new_page(measure: ET.Element) -> None:
    pr = measure.find("print")
    if pr is None:
        pr = ET.Element("print")
        measure.insert(0, pr)
    pr.set("new-page", "yes")


def _merge(xmls: list[str]) -> str:
    """Accoda le pagine parte per parte. Nessuna parte si perde: se le pagine hanno un numero di parti diverso, chi manca
    tace (battute di pausa) e il numero di parti di ogni pagina resta scritto nel file (`omr-parts-per-page`), così l'app
    può raggruppare i righi. L'inizio di ogni pagina è segnato con <print new-page="yes"/>."""
    roots = [safe_fromstring(x) for x in xmls]
    marks = [rhythm.read_marks(r) for r in roots]
    pages = [r.findall("part") for r in roots]
    counts = [len(p) for p in pages]
    total = max(counts)
    base = roots[0]
    plist = base.find("part-list")
    while len(base.findall("part")) < total:
        i = len(base.findall("part"))
        src = next(k for k, c in enumerate(counts) if c > i)
        names = roots[src].findall("part-list/score-part")
        sp = copy.deepcopy(names[i]) if i < len(names) else ET.Element("score-part", {"id": "P"})
        pid = f"P{i + 1}"
        if any(p.get("id") == pid for p in base.findall("part")):
            pid = f"P{i + 1}x"
        old = sp.get("id") or ""
        for el in sp.iter():
            if (el.get("id") or "").startswith(old):
                el.set("id", pid + el.get("id")[len(old):])
        if plist is not None:
            plist.append(sp)
        new = ET.SubElement(base, "part", {"id": pid})
        for m in _silent_measures(pages[0][0]) if pages[0] else []:
            new.append(m)
    out = base.findall("part")
    for page in pages[1:]:
        if not page:
            continue
        for i, dst in enumerate(out):
            measures = page[i].findall("measure") if i < len(page) else _silent_measures(page[0])
            if measures:
                _mark_new_page(measures[0])
            for m in measures:
                dst.append(m)
    for p in out:
        for n, m in enumerate(p.findall("measure"), 1):
            m.set("number", str(n))
    # le battute più lunghe si rinumerano; «ritmo già esaminato» vale solo se lo è stato su tutte le pagine
    if any(m.examined for m in marks):
        rhythm.write_marks(base, None, None, examined=all(m.examined for m in marks))
    said = {rhythm.read_field(r, second_read.READINGS_FIELD) for r in roots}      # basta una pagina
    rhythm.set_field(base, second_read.READINGS_FIELD, "disagree" if "disagree" in said else "single" if "single" in said else None)
    if len(set(counts)) > 1:
        ident = base.find("identification")
        if ident is None:
            ident = ET.Element("identification")
            after = [k for k, c in enumerate(base) if c.tag in ("work", "movement-number", "movement-title")]
            base.insert(max(after, default=-1) + 1, ident)
        misc = ident.find("miscellaneous")
        if misc is None:
            misc = ET.SubElement(ident, "miscellaneous")
        ET.SubElement(misc, "miscellaneous-field", {"name": "omr-parts-per-page"}).text = ",".join(map(str, counts))
    return ET.tostring(base, encoding="unicode", xml_declaration=True)


def transcribe(images: list[tuple[str, bytes]], auto_rotate: bool = True,
               max_pages: int | None = None) -> tuple[str, list[dict]]:
    """images = [(filename, bytes)] → (musicxml, controlli informativi)."""
    if max_pages is not None and sum(count_pages(d, fn) for fn, d in images) > max_pages:
        raise OMRError("TOO_MANY_PAGES", f"massimo {max_pages} pagine per lavoro")
    info: list[dict] = []
    xmls = []
    bar_length: str | None = None
    with tempfile.TemporaryDirectory(prefix="omr_") as wd:
        for i, img in enumerate(iter_pages(images)):
            if auto_rotate:
                xml, deg = page_to_musicxml(img, wd, i, bar_length)
            else:
                xml, deg = _read_twice(img, wd, f"p{i}", bar_length), 0
                if xml is None:
                    raise OMRError("NO_STAFF_FOUND", f"nessun pentagramma trovato nella pagina {i + 1}")
            del img
            if deg:
                info.append({"code": "ROTATED", "page": i + 1, "degrees": deg})
            xmls.append(xml)
            length = rhythm.read_marks(safe_fromstring(xml)).length      # vale per la pagina dopo, se non scrive il tempo
            bar_length = None if length == "0" else length or bar_length
    if not xmls:
        raise OMRError("INVALID_INPUT", "nessuna pagina nel lavoro")
    if len(xmls) > 1:
        counts = [len(safe_fromstring(x).findall("part")) for x in xmls]
        if len(set(counts)) > 1:   # le pagine non hanno le stesse parti: l'unione per indice può mescolarle
            info.append({"code": "PAGE_PART_MISMATCH", "partsPerPage": counts})
    return (xmls[0] if len(xmls) == 1 else _merge(xmls)), info
