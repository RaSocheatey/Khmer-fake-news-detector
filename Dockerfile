# Production image: React app + FastAPI + both trained models.
#   docker build -t sachak .
#   docker run -p 8000:8000 sachak        -> http://localhost:8000
# Hosts that set $PORT (Hugging Face Spaces, Render, Railway) are supported.

# ---- 1. build the web app ----
FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web ./
RUN npm run build

# ---- 2. Python API + models ----
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[app]"

COPY configs ./configs
COPY data/demo ./data/demo
COPY data/known_fake_images ./data/known_fake_images
COPY examples ./examples
COPY --from=web /web/dist ./web/dist

# downloads public data and trains both models at build time (~4 min)
RUN kfn demo && kfn benchmark

EXPOSE 8000
CMD ["sh", "-c", "kfn serve --host 0.0.0.0 --port ${PORT:-8000}"]
