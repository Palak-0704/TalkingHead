# Web + Colab orchestrator image (suitable for Render / cloud CPU hosting).
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 && rm -rf /var/lib/apt/lists/*

WORKDIR /srv
COPY backend/requirements.txt backend/
RUN pip install --no-cache-dir -r backend/requirements.txt google-colab-cli==0.8.1

COPY backend backend
COPY frontend frontend

ENV ENGINE=colab \
    AVATAR=mesh \
    COLAB_AUTH=oauth2 \
    DATA_DIR=/var/data \
    MAX_UPLOAD_MB=20 \
    MAX_AVATAR_MB=50 \
    MAX_AUDIO_SECONDS=30 \
    JOB_TTL_HOURS=24

WORKDIR /srv/backend
# One worker process: the job queue lives in memory and Colab runs one job at a time.
CMD ["sh", "-c", "uvicorn app.main:create_app --factory --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
