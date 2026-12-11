FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml .python-version CONTRACTS.md ./
COPY quasar ./quasar
# Frozen tool definitions both models were trained with; quasar/contract.py loads them at import time.
COPY contracts/tools_v1.json ./contracts/tools_v1.json
COPY astro-data/data/v1/data/bright_stars.csv ./astro-data/data/v1/data/bright_stars.csv
COPY astro-data/data/v1/data/deep_sky.csv ./astro-data/data/v1/data/deep_sky.csv

RUN uv sync --no-dev

ENV QUASAR_LLM_URL=http://llama-server:8080/v1
EXPOSE 8000

CMD ["uv", "run", "uvicorn", "quasar.backend.app:app", "--host", "0.0.0.0", "--port", "8000"]
