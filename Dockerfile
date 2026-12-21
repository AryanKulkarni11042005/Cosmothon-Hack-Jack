FROM node:20-slim AS frontend-builder

WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend ./
RUN npm run build

FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml .python-version CONTRACTS.md ./
COPY quasar ./quasar
# Frozen tool definitions both models were trained with; quasar/contract.py loads them at import time.
COPY contracts/tools_v1.json ./contracts/tools_v1.json
COPY astro-data/data/v1/data/bright_stars.csv ./astro-data/data/v1/data/bright_stars.csv
COPY astro-data/data/v1/data/deep_sky.csv ./astro-data/data/v1/data/deep_sky.csv
COPY --from=frontend-builder /frontend/dist ./frontend/dist

RUN uv sync --no-dev

ENV QUASAR_LLM_URL=http://llama-server:8080/v1
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"

CMD ["uv", "run", "uvicorn", "quasar.backend.app:app", "--host", "0.0.0.0", "--port", "8000"]
