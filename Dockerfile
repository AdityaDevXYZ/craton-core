FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8080 \
    CRATON_HOST=0.0.0.0 \
    CRATON_STATE_DIR=/data/brain_state \
    CRATON_PERSIST=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev curl \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 10001 craton \
    && mkdir -p /app /data/brain_state \
    && chown -R craton:craton /app /data

WORKDIR /app

COPY pyproject.toml README.md validator.py craton_server.py kaggle_runner.py train_craton_v2_kaggle.py train_lora_kaggle.py generate_lora_kaggle.py ./
COPY craton_v2 ./craton_v2
COPY templates ./templates
COPY static ./static

RUN pip install --upgrade pip \
    && pip install --no-cache-dir ".[persistence]" \
    && chown -R craton:craton /app /data

USER craton

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${PORT}/healthz" || exit 1

CMD ["sh", "-c", "exec craton serve --host 0.0.0.0 --port ${PORT} --persist --state-dir ${CRATON_STATE_DIR}"]
