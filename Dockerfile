FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/tmp/hf_cache \
    PORT=7860

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.cloud.txt ./backend/requirements.cloud.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r backend/requirements.cloud.txt && \
    pip install --no-cache-dir --no-deps facenet-pytorch==2.6.0

COPY DeepfakeBench ./DeepfakeBench
COPY backend ./backend

# Bake FP16 SwinV2 & SigLIP AI-Gen checkpoints into the container for cold-start readiness
RUN python backend/download_ai_models.py && rm -rf /tmp/hf_cache

# Support Hugging Face Spaces non-root UID 1000 for SQLite DB & dataset imports
RUN chmod -R 777 /app/backend/app /app/backend/datasets

WORKDIR /app/backend
EXPOSE 7860

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
