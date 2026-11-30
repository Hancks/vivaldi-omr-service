"""Da immagini a MusicXML con homr.

- homr gira in **processi di lavoro persistenti** (uno per lavoro in parallelo): i modelli restano caricati tra una pagina
  e l'altra. Misurato su Aruba CS GP.8-16 (2026-11-29): 31,2 s → 25,9 s a pagina con **note identiche** (stessa
  accuratezza vs verità). Il titolo NON viene letto (OCR del titolo spento: a noi non serve e costa tempo).
  Ogni processo viene rinnovato dopo `OMR_TASKS_PER_WORKER` pagine (difesa contro perdite di memoria).
- Orientamento EXIF applicato prima di tutto.
- Se homr non trova righi, si riprova ruotando di 90° e 270° (una foto «di lato» altrimenti fallisce).
- Più pagine → le battute delle pagine successive vengono accodate alle stesse parti e rinumerate.
"""
from __future__ import annotations

import concurrent.futures as cf
import io
import multiprocessing as mp
import os
import tempfile
import threading
import xml.etree.ElementTree as ET  # solo per serializzare

from defusedxml.ElementTree import fromstring as safe_fromstring
from PIL import Image, ImageOps

PAGE_TIMEOUT_S = int(os.environ.get("OMR_PAGE_TIMEOUT_S", "180"))
WORKERS = int(os.environ.get("OMR_MAX_PARALLEL", "2"))
TASKS_PER_WORKER = int(os.environ.get("OMR_TASKS_PER_WORKER", "50"))

_weights_ok = False  # per processo di lavoro
_pool: cf.ProcessPoolExecutor | None = None
_pool_lock = threading.Lock()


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


def _reset_pool() -> None:
    global _pool
    with _pool_lock:
        if _pool is not None:
            _pool.shutdown(wait=False, cancel_futures=True)
        _pool = None


class OMRError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _decode(data: bytes, filename: str) -> list[Image.Image]:
    if filename.lower().endswith(".pdf") or data[:4] == b"%PDF":
        import pypdfium2 as pdfium  # dipendenza di homr
        pdf = pdfium.PdfDocument(data)
        return [pdf[i].render(scale=300 / 72).to_pil().convert("RGB") for i in range(len(pdf))]
    try:
        img = Image.open(io.BytesIO(data))
    except Exception as e:  # noqa: BLE001
        raise OMRError("INVALID_INPUT", f"immagine non leggibile: {filename}") from e
    return [ImageOps.exif_transpose(img).convert("RGB")]


def _run_homr(img: Image.Image, workdir: str, name: str) -> str | None:
    path = os.path.join(workdir, f"{name}.png")
    img.save(path)
    fut = _get_pool().submit(_homr_page, path)
    try:
        return fut.result(timeout=PAGE_TIMEOUT_S)
    except cf.TimeoutError as e:
        _reset_pool()  # il processo bloccato va buttato via, non solo abbandonato
        raise OMRError("TIMEOUT", f"homr oltre {PAGE_TIMEOUT_S}s") from e
    except cf.process.BrokenProcessPool as e:  # processo morto (es. memoria esaurita)
        _reset_pool()
        raise OMRError("OMR_FAILED", "processo di lavoro interrotto") from e
    except RuntimeError as e:
        raise OMRError("OMR_FAILED", str(e)) from e


def page_to_musicxml(img: Image.Image, workdir: str, idx: int) -> tuple[str, int]:
    """Ritorna (musicxml, gradi di rotazione applicati)."""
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


def transcribe(images: list[tuple[str, bytes]], auto_rotate: bool = True) -> tuple[str, list[dict]]:
    """images = [(filename, bytes)] → (musicxml, controlli informativi)."""
    pages: list[Image.Image] = []
    for fn, data in images:
        pages.extend(_decode(data, fn))
    info: list[dict] = []
    xmls = []
    with tempfile.TemporaryDirectory(prefix="omr_") as wd:
        for i, img in enumerate(pages):
            if auto_rotate:
                xml, deg = page_to_musicxml(img, wd, i)
            else:
                xml, deg = _run_homr(img, wd, f"p{i}"), 0
                if xml is None:
                    raise OMRError("NO_STAFF_FOUND", f"nessun pentagramma trovato nella pagina {i + 1}")
            if deg:
                info.append({"code": "ROTATED", "page": i + 1, "degrees": deg})
            xmls.append(xml)
    return (xmls[0] if len(xmls) == 1 else _merge(xmls)), info
