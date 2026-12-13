# Multi-stage Dockerfile for RoboQA Studio (Render Free Tier & Self-Hosted Docker)
# Stage 1: Build React + Vite frontend
FROM node:22-slim AS frontend-builder
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: Lightweight Python FastAPI + Headless OpenCV + FFmpeg runtime
FROM python:3.11-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH="/home/user/.local/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    ROBOQA_PUBLIC_MODE=1 \
    ROBOQA_MAX_UPLOAD_MB=50 \
    ROBOQA_MAX_EXTRACT_MB=120 \
    ROBOQA_MAX_SESSIONS=8

WORKDIR /home/user/app

COPY --chown=user:user requirements.txt ./
# 容器环境替换 opencv-python 为无头版本以节省内存与镜像体积
RUN grep -v "^opencv-python" requirements.txt > requirements.docker.txt && \
    echo "opencv-python-headless>=4.10.0" >> requirements.docker.txt && \
    pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.docker.txt && \
    rm -f requirements.docker.txt

COPY --chown=user:user backend ./backend
COPY --chown=user:user scripts ./scripts
COPY --chown=user:user sample_dirty_data ./sample_dirty_data
COPY --chown=user:user tests ./tests
COPY --chown=user:user --from=frontend-builder /build/frontend/dist ./frontend/dist

EXPOSE 10000
CMD ["sh", "-c", "python -m uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1"]
