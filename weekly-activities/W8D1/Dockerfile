FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    API_HOST=0.0.0.0 \
    API_PORT=8000 \
    OLLAMA_BASE_URL=http://host.docker.internal:11434 \
    W8D1_ENABLE_OLLAMA=true

WORKDIR /app

COPY requirements-docker.txt /app/requirements-docker.txt
RUN pip install --no-cache-dir -r /app/requirements-docker.txt

COPY __init__.py /app/W8D1/__init__.py
COPY src /app/W8D1/src

RUN adduser --disabled-password --gecos "" appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"API_PORT\", \"8000\")}/health', timeout=3)"

CMD ["sh", "-c", "uvicorn W8D1.src.api:app --host ${API_HOST:-0.0.0.0} --port ${API_PORT:-8000}"]
