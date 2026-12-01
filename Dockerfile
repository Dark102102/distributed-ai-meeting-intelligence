# Three images from one Dockerfile:
#   app - API and coordinator worker (no PyTorch, small)
#   ml  - ASR and LLM workers (CPU PyTorch + Transformers)
#   ui  - Streamlit review dashboard (talks only to the API)
# docker-compose.yml picks the image and command for each container.
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /data/storage /models \
    && chown -R appuser /data /models

FROM base AS app
COPY meetflow ./meetflow
COPY scripts ./scripts
USER appuser
EXPOSE 8000
CMD ["uvicorn", "meetflow.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

FROM base AS ui
COPY requirements-ui.txt .
RUN pip install -r requirements-ui.txt
COPY ui ./ui
USER appuser
EXPOSE 8501
CMD ["streamlit", "run", "ui/app.py", "--server.port=8501", "--server.address=0.0.0.0", \
     "--server.headless=true", "--server.maxUploadSize=100", "--browser.gatherUsageStats=false", \
     "--client.toolbarMode=viewer"]

FROM base AS ml
ARG TORCH_VERSION=2.15.0
RUN pip install "torch==${TORCH_VERSION}" --index-url https://download.pytorch.org/whl/cpu
COPY requirements-ml.txt .
RUN pip install -r requirements-ml.txt
# Model weights are downloaded on first use into this directory (a Docker volume).
ENV HF_HOME=/models \
    HF_HUB_DISABLE_TELEMETRY=1
COPY meetflow ./meetflow
COPY scripts ./scripts
USER appuser
