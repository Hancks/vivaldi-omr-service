# omr-homr — servizio OMR della suite VivaldiStudio

Foto o PDF di uno spartito → **MusicXML**, con un **giudizio di qualità** (`ok` / `suspect`) che dice al chiamante quando la lettura è dubbia.
Motore: [homr](https://github.com/liebharc/homr) 0.7.1 (**AGPL-3.0**; i suoi file non sono modificati, ma a runtime `app/staff_links.py` filtra l'unione dei righi). Questo servizio è distribuito con la stessa licenza (AGPL-3.0).

## API v1 (JSON, `Authorization: Bearer <OMR_API_KEY>`, descrizione OpenAPI su `/openapi.json`)

| Metodo | Percorso | Cosa fa |
|---|---|---|
| `POST` | `/v1/jobs` | `{"images":[{"filename","data_b64"}], "options":{"autoRotate":true}}` (**massimo 3 pagine** per lavoro, contando le pagine dei PDF · ≤15 MB per file · ≤40 MB per lavoro · ≤40 MP per pagina) → `202 {jobId, status}` · `413 TOO_MANY_PAGES` / `413 TOO_LARGE` · `429 BUSY` + `Retry-After` se la coda è piena |
| `POST` | `/v1/photo-check` | stesso corpo di `/v1/jobs` → `200 {pages:[{issues:[{code, side?, staves?}]}]}`: `EDGE`, `SHADOW`, `OTHER_SHEET`, `BLURRED`. Non legge la musica e non blocca nulla |
| `GET` | `/v1/jobs/{id}?wait=25` | stato `queued/processing/done/error`; attesa fino a 25 s. Con `done`: `result.parts`, `result.quality {verdict, checks}`, `result.musicxml` (inline se ≤1 MB), `result.musicxmlUrl`, `timingsMs` |
| `GET` | `/v1/jobs/{id}/musicxml` | il file MusicXML |
| `DELETE` | `/v1/jobs/{id}` | cancella subito immagini e risultato |
| `GET` | `/healthz` · `/source` | stato e versione · link al sorgente (obbligo AGPL) |

**Controlli di qualità** (`checks`): `BAR_DURATION_MISMATCH` (battuta interna più lunga/corta del tempo), `PART_MEASURE_COUNT_MISMATCH`,
`NO_MEASURES` → verdetto `suspect`. `ROTATED` è solo informativo. **Errori**: `NO_STAFF_FOUND` (anche dopo aver ruotato la pagina di 90°/270°),
`OMR_FAILED`, `TIMEOUT`, `TOO_LARGE` (pagina oltre i pixel ammessi).

## Come funziona
- homr gira in processi di lavoro persistenti (modelli già caricati tra una pagina e l'altra; OCR del titolo spento): stesse note della riga di comando, ~17% più veloce.
- Orientamento EXIF + nuovo tentativo ruotando la pagina se non si trovano pentagrammi.
- Più pagine: le battute vengono accodate alle stesse parti.
- Sicurezza: il corpo della richiesta oltre ~54 MB viene rifiutato prima di leggerlo; le pagine si disegnano una alla volta
  (un PDF enorme viene ridotto a ≤40 MP); un processo homr bloccato oltre il timeout viene **ucciso** e gli altri lavori in corso
  vengono ripetuti una volta invece di fallire.
- Immagini e risultati solo in memoria/temporanei, cancellati al `DELETE` o dopo 1 ora; nessun contenuto nei log.

## Variabili d'ambiente
`OMR_API_KEY` (obbligatoria) · `OMR_MAX_PARALLEL` (2: ~2 GB di RAM per pagina in lavorazione) · `OMR_MAX_QUEUE` (20) · `OMR_RETENTION_S` (3600) ·
`OMR_PAGE_TIMEOUT_S` (180) · `OMR_MAX_PAGE_PIXELS` (40000000) · `OMR_ROOT_PATH` (prefisso dietro un reverse proxy, es. `/omr`) · `SOURCE_URL`. Prove locali senza chiave: `OMR_ALLOW_NO_AUTH=1`.

## Avvio
```bash
docker build -t omr-homr . && docker run -p 8000:8000 -e OMR_API_KEY=... omr-homr
# oppure in locale
uv venv --python 3.12 .venv && uv pip install -r requirements-dev.txt && OMR_API_KEY=... .venv/bin/uvicorn app.main:app
```
Un solo processo uvicorn (lo stato dei lavori è in memoria).

## Test
`PATH=.venv/bin:$PATH .venv/bin/python -m pytest -q` — test veloci sui controlli di qualità. I test col motore vero usano immagini di prova
non incluse nel repository (spartiti protetti da diritto d'autore): senza `tests/fixtures/` vengono saltati.
