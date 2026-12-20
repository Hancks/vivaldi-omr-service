"""Da immagini a MusicXML con homr.

- homr gira in **processi di lavoro persistenti** (uno per lavoro in parallelo): i modelli restano caricati tra una pagina
  e l'altra. Misurato su Aruba CS GP.8-16 (2026-11-29): 31,2 s → 25,9 s a pagina con **note identiche** (stessa
  accuratezza vs verità). Il titolo NON viene letto (OCR del titolo spento: a noi non serve e costa tempo).
  Ogni processo viene rinnovato dopo `OMR_TASKS_PER_WORKER` pagine (difesa contro perdite di memoria).
- Orientamento EXIF applicato prima di tutto.
- Foglio di lato (righi verticali, `is_sideways`) → si leggono le rotazioni 90°/270° in parallelo e si tiene la migliore.
  Foglio dritto: se homr non trova righi, si riprova ruotando di 90° e 270°.
- Più pagine → le battute delle pagine successive vengono accodate alle stesse parti e rinumerate.
"""
from __future__ import annotations

import concurrent.futures as cf
import io
import multiprocessing as mp
import os
import tempfile
import threading
import warnings
import xml.etree.ElementTree as ET  # solo per serializzare

from defusedxml.ElementTree import fromstring as safe_fromstring
from PIL import Image, ImageOps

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


def _homr_page(path: str) -> str | None:
    """Eseguito DENTRO un processo di lavoro: homr in-process (modelli caricati una volta per processo)."""
    import homr.main as hm
    from homr.music_xml_generator import XmlGeneratorArguments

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
    return open(out, encoding="utf-8").read() if os.path.exists(out) else None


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


def run_in_pool(fn, arg):
    """Esegue fn(arg) in un processo di lavoro.

    - Oltre PAGE_TIMEOUT_S → il pool viene resettato (processi uccisi) e il lavoro fallisce con TIMEOUT.
    - Se il pool viene buttato via per colpa di un ALTRO lavoro (o un processo muore), si riprova UNA volta
      su un pool nuovo: i lavori «innocenti» non falliscono. Due crolli di fila → OMR_FAILED.
    """
    for attempt in (1, 2):
        pool = _get_pool()
        try:
            fut = pool.submit(fn, arg)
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


def _run_homr(img: Image.Image, workdir: str, name: str) -> str | None:
    path = os.path.join(workdir, f"{name}.png")
    img.save(path)
    return run_in_pool(_homr_page, path)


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


def page_to_musicxml(img: Image.Image, workdir: str, idx: int) -> tuple[str, int]:
    """Ritorna (musicxml, gradi di rotazione applicati).

    Foglio di lato → si leggono IN PARALLELO le due rotazioni (90°/270°: non si sa da che parte è girato) e si tiene la
    lettura migliore: prima il verdetto `ok`, poi più note. Foglio dritto → 0°, e 90°/270° solo se homr non trova righi."""
    from . import quality

    if is_sideways(img):
        cands = {deg: img.rotate(deg, expand=True) for deg in (90, 270)}
        with cf.ThreadPoolExecutor(max_workers=2) as ex:
            futs = {deg: ex.submit(_run_homr, im, workdir, f"p{idx}_r{deg}") for deg, im in cands.items()}
            results = {deg: f.result() for deg, f in futs.items()}
        good = [(quality.check(x)["verdict"] == "ok", _pitched_notes(x), deg, x) for deg, x in results.items() if x]
        if good:
            _, _, deg, xml = max(good)
            return xml, deg
        xml = _run_homr(img, workdir, f"p{idx}_r0")   # rilevazione sbagliata: ultima prova dritta
        if xml is not None:
            return xml, 0
    else:
        for deg in (0, 90, 270):
            cand = img if deg == 0 else img.rotate(deg, expand=True)
            xml = _run_homr(cand, workdir, f"p{idx}_r{deg}")
            if xml is not None:
                return xml, deg
    raise OMRError("NO_STAFF_FOUND", f"nessun pentagramma trovato nella pagina {idx + 1} (anche ruotandola)")


def _merge(xmls: list[str]) -> str:
    base = safe_fromstring(xmls[0])
    base_parts = base.findall("part")
    for x in xmls[1:]:
        other = safe_fromstring(x).findall("part")
        for i, p in enumerate(other):
            if i < len(base_parts):
                for m in p.findall("measure"):
                    base_parts[i].append(m)
    for p in base_parts:
        for n, m in enumerate(p.findall("measure"), 1):
            m.set("number", str(n))
    return ET.tostring(base, encoding="unicode", xml_declaration=True)


def transcribe(images: list[tuple[str, bytes]], auto_rotate: bool = True,
               max_pages: int | None = None) -> tuple[str, list[dict]]:
    """images = [(filename, bytes)] → (musicxml, controlli informativi)."""
    if max_pages is not None and sum(count_pages(d, fn) for fn, d in images) > max_pages:
        raise OMRError("TOO_MANY_PAGES", f"massimo {max_pages} pagine per lavoro")
    info: list[dict] = []
    xmls = []
    with tempfile.TemporaryDirectory(prefix="omr_") as wd:
        for i, img in enumerate(iter_pages(images)):
            if auto_rotate:
                xml, deg = page_to_musicxml(img, wd, i)
            else:
                xml, deg = _run_homr(img, wd, f"p{i}"), 0
                if xml is None:
                    raise OMRError("NO_STAFF_FOUND", f"nessun pentagramma trovato nella pagina {i + 1}")
            del img
            if deg:
                info.append({"code": "ROTATED", "page": i + 1, "degrees": deg})
            xmls.append(xml)
    if not xmls:
        raise OMRError("INVALID_INPUT", "nessuna pagina nel lavoro")
    if len(xmls) > 1:
        counts = [len(safe_fromstring(x).findall("part")) for x in xmls]
        if len(set(counts)) > 1:   # le pagine non hanno le stesse parti: l'unione per indice può mescolarle
            info.append({"code": "PAGE_PART_MISMATCH", "partsPerPage": counts})
    return (xmls[0] if len(xmls) == 1 else _merge(xmls)), info
