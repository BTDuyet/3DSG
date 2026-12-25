# Lightweight CPU image for serving FastAPI + Viser over pre-trained outputs/<scene>/ artifacts.
# Heavy GPU training stages (COLMAP, gsplat, SAM 2, SigLIP, Depth Anything V2) run on
# Linux CUDA / Google Colab via notebooks/colab_pipeline.ipynb.

FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SEMANTIC_3DGS_OUTPUTS_ROOT=/app/outputs \
    SEMANTIC_3DGS_DEVICE=cpu

WORKDIR /app

# Minimal runtime system libraries for opencv-python-headless
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU base + viewer dependencies without pulling CUDA wheels
COPY pyproject.toml ./
COPY src ./src
COPY scripts ./scripts
COPY configs ./configs

RUN pip install --upgrade pip \
    && pip install -e ".[viewer]" \
    && useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/outputs \
    && chown -R appuser:appuser /app

USER appuser

# 8000 = FastAPI REST API, 8080 = Viser 3D web viewer
EXPOSE 8000 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
