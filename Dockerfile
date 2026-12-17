# Serving image. CPU only: it runs the TF-IDF baseline or an ONNX-exported
# encoder, neither of which needs PyTorch or a GPU.
#
#   docker build -t titling .
#   docker run -p 8000:8000 -v "$PWD/artifacts/champion:/model:ro" titling
#
# The model is mounted, not baked in: the image is built once per code change
# and the model is chosen at deploy time from the registry.
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencies first, so code changes do not invalidate this layer.
COPY pyproject.toml ./
COPY src/titling/__init__.py src/titling/__init__.py
RUN pip install . onnxruntime "transformers>=4.44"

COPY config ./config
COPY src ./src
RUN pip install --no-deps -e .

RUN useradd --create-home --uid 10001 app && mkdir /app/logs && chown app /app/logs
USER app

ENV MODEL_DIR=/model \
    AUDIT_LOG=/app/logs/predictions.jsonl
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')"

CMD ["uvicorn", "titling.api:app", "--host", "0.0.0.0", "--port", "8000"]
