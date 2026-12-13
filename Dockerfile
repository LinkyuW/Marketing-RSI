FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY pyproject.toml README.md ./
COPY medicalrsi ./medicalrsi
COPY harness_rsi ./harness_rsi
COPY configs ./configs

RUN pip install --no-cache-dir -e ".[marketing,backend]" \
    && useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/data /app/runs \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3)" || exit 1

CMD ["harness-server", "--host", "0.0.0.0", "--port", "8000", "--provider", "replay", "--dataset", "/app/data/synthetic-v1", "--db", "/app/runs/control_plane.sqlite", "--runs-root", "/app/runs/harness_rsi"]
