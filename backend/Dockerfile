# Stage 1: Builder - install dependencies
FROM python:3.15-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.11.29 /uv /usr/local/bin/uv

WORKDIR /build

COPY pyproject.toml uv.lock ./

# Only what serving the ONNX model needs, at the locked versions: no PyTorch, no training tools.
# The project itself is not installed; PYTHONPATH points at /app instead.
RUN uv sync --locked --no-default-groups --no-install-project

# Stage 2: Runtime - lean image
FROM python:3.15-slim

RUN groupadd --gid 1000 app && \
    useradd --uid 1000 --gid app --shell /bin/bash --create-home app

WORKDIR /app

COPY --from=builder /build/.venv /app/.venv

# Copy application source. PYTHONPATH=/app makes ml.* and backend.* importable.
COPY backend/ ./backend/
COPY ml/__init__.py ml/int8.py ml/int8_probe.onnx ./ml/
COPY ml/training/ ./ml/training/
COPY ml/utils/ ./ml/utils/
COPY monitoring/ ./monitoring/

# Models are volume-mounted at runtime (see docker-compose.yml), not copied in.

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH="/app" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

EXPOSE 8000

# Corrections go to SQLite here when there is no Postgres, so the app user has to own it.
RUN mkdir -p /app/data && chown app:app /app/data

USER app

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD python -c "import httpx; r = httpx.get('http://localhost:8000/health'); r.raise_for_status()"

CMD ["python", "-m", "uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
