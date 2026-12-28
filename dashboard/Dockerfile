FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    "streamlit>=1.68.0,<2" \
    httpx==0.29.0 \
    "plotly>=5.10.0,<6" \
    pandas==2.3.3 \
    loguru==0.8.0

COPY dashboard/ ./dashboard/
# The Feedback page lists the intent names from this one file.
COPY ml/training/labels.py ./ml/training/labels.py

RUN mkdir -p /app/dashboard/logs

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
