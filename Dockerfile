# omr-homr v1 — homr (AGPL-3.0, file intatti; filtro a runtime in app/staff_links.py) dietro un'API FastAPI. CPU-only, x86_64 o arm64.
FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*
RUN useradd -m omr
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# scarica i modelli CPU nell'immagine (da root: homr li salva nella sua cartella di installazione)
RUN homr --init && python -c "import homr.main as h; h.download_weights(segnet_use_gpu=False, transformer_use_gpu=False, coreml_encoder=False)"
USER omr
COPY --chown=omr app ./app
ENV PYTHONUNBUFFERED=1 OMR_MAX_PARALLEL=2 OMR_MAX_QUEUE=20 OMR_RETENTION_S=3600
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/healthz')"
# un solo processo: lo stato dei lavori è in memoria
ENV OMR_ROOT_PATH=""
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1 --root-path \"$OMR_ROOT_PATH\""]
