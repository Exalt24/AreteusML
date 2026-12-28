FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

# The same versions the tests run against, read from uv.lock.
COPY --from=ghcr.io/astral-sh/uv:0.11.29 /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock /tmp/lock/
RUN cd /tmp/lock \
    && uv export --locked --all-groups --no-hashes --no-emit-project --quiet -o /tmp/constraints.txt \
    && pip install --no-cache-dir -c /tmp/constraints.txt streamlit httpx plotly pandas loguru \
    && rm -rf /tmp/lock /tmp/constraints.txt /usr/local/bin/uv

COPY dashboard/ ./dashboard/
# The published run's reports, shown until you mount reports of your own.
COPY results/ ./results/
# The Feedback page lists the intent names from this one file.
COPY ml/training/labels.py ./ml/training/labels.py

# The dashboard only writes its log, so it does not need root.
RUN useradd --uid 1000 --create-home app && mkdir -p /app/dashboard/logs && chown app /app/dashboard/logs
USER app

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
